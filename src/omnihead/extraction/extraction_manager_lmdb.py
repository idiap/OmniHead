# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

import os
import pickle

import lmdb
import numpy as np

from omnihead.extraction.extraction_manager import BaseFeatureExtractionManager, to_numpy


def _serialize_dict(feature_dict):
    """
    Serialize a feature dictionary into bytes.

    Each value is converted to a numpy-friendly representation before
    pickling the whole dictionary.  Torch tensors are moved to CPU /
    converted to numpy so the stored file does not depend on PyTorch.

    NumPy arrays are stored as raw ``bytes`` + ``dtype`` + ``shape``
    instead of being pickled directly, making the resulting blob
    **independent of the NumPy version** (no NumPy 1.x / 2.x
    incompatibility).

    Parameters
    ----------
    feature_dict : dict
        ``{feature_name: value}`` – values can be ``None``, ``str``,
        ``np.ndarray``, ``torch.Tensor``, or any array-like.

    Returns
    -------
    bytes
    """
    clean = {}
    for k, v in feature_dict.items():
        if v is None:
            continue
        if isinstance(v, str):
            clean[k] = v
        else:
            arr = to_numpy(v)
            clean[k] = {
                "__np__": True,
                "bytes": arr.tobytes(),
                "dtype": str(arr.dtype),
                "shape": arr.shape,
            }
    # protocol 4 (Python 3.4+) – only plain Python objects in the stream.
    return pickle.dumps(clean, protocol=4)


def _deserialize_dict(raw_bytes):
    """
    Deserialize bytes produced by :func:`_serialize_dict`.

    Handles both the new format (raw bytes + dtype + shape) and legacy
    entries that were pickled with ``np.ndarray`` objects directly.

    Returns
    -------
    dict
        ``{feature_name: value}``
    """
    d = pickle.loads(raw_bytes)
    for k, v in d.items():
        if isinstance(v, dict) and v.get("__np__"):
            d[k] = np.frombuffer(v["bytes"], dtype=v["dtype"]).reshape(v["shape"])
    return d


# --------------------------------------------------------
# FeatureExtractionManager for LMDB format
# --------------------------------------------------------
class FeatureExtractionManagerLMDB(BaseFeatureExtractionManager):
    """
    Feature extraction manager that persists extracted features in an
    **LMDB** database instead of HDF5.

    Storage layout
    --------------
    Each entry is stored as::

        key   = "<image_key>"   (UTF-8 encoded)
        value = pickle({feature_name: np.ndarray | str, ...})

    An auxiliary key ``__keys__`` keeps the sorted list of all image keys
    so the database can be enumerated without a full cursor scan.

    The database is stored as a **single file** (``subdir=False``) with
    the extension ``.lmdb``.

    The API (``__init__``, ``dump``, ``dump_failed``, ``collect``) is
    identical to the HDF5 variant so that extraction scripts only need to
    swap the import.

    Parameters
    ----------
    cfg : namespace
        Configuration object with at least ``output_dir`` and
        ``feature_name`` attributes.
    map_size : int, optional
        Maximum size of the LMDB memory-map in bytes.  Defaults to
        1 TB which is a virtual upper-bound – actual disk usage equals the
        amount of data written.  Increase only if you hit ``MapFullError``.
    """

    # Default 1 TB – LMDB will only allocate pages on demand.
    DEFAULT_MAP_SIZE = 1 << 40  # 1 TB

    def __init__(self, output_dir, file_name, map_size=None, write_frequency=500):
        self.map_size = map_size or self.DEFAULT_MAP_SIZE
        self.write_frequency = write_frequency
        
        super().__init__(output_dir=output_dir, file_name=file_name)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def on_init(self):
       
        if self.output_path.endswith('.lmdb'):
            os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
            self.lmdb_path = self.output_path
        else:
            os.makedirs(self.output_path, exist_ok=True)
            self.lmdb_path = os.path.join(self.output_path, f"{self.file_name}.lmdb")

        self.failed_frames_file = self.lmdb_path.replace('.lmdb', '_failed.txt')

        # Remove previous database file if it exists (mirrors HDF5 behaviour).
        # With subdir=False LMDB creates a single file + a lock file.
        for suffix in ("", "-lock"):
            p = self.lmdb_path + suffix
            if os.path.exists(p):
                os.remove(p)

        # Open a fresh LMDB environment as a single file.
        self.env = lmdb.open(
            self.lmdb_path,
            map_size=self.map_size,
            subdir=False, # single file, no directory
            lock = True, # allow concurrent access (multiple processes can write safely)
            readonly=False,
            meminit=False,
            map_async=True, # defer syncing to disk for better performance; call env.sync() in collect() to ensure data is flushed
        )

        # Track inserted image keys for later enumeration.
        self._image_keys: set[str] = set()

        # Write buffer for batching transactions.
        self._write_buffer: list[tuple[bytes, bytes]] = []

        # Make sure the failed file exists.
        self._init_failed_file()

    def collect(self):
        """Flush remaining buffer, persist key index, and close the LMDB environment."""
        if hasattr(self, "env") and self.env:
            # Flush any remaining buffered writes.
            self._flush_buffer()
            # Persist the sorted list of image keys for easy enumeration.
            try:
                with self.env.begin(write=True) as txn:
                    txn.put(
                        b"__keys__",
                        pickle.dumps(sorted(self._image_keys),
                                     protocol=4),
                    )
            except lmdb.Error:
                pass  # environment may already be closed
            self.env.sync()
            self.env.close()
            self.env = None

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    def _flush_buffer(self):
        """Write all buffered entries in a single transaction."""
        if not self._write_buffer:
            return
        with self.env.begin(write=True) as txn:
            for key, val in self._write_buffer:
                txn.put(key, val)
        self._write_buffer.clear()

    def dump(self, instance_name, output):
        """
        Buffer features for a single image and flush when the buffer
        reaches ``write_frequency``.

        The entry is stored as::

            key   = "<image_key>"  (the key_frame part of instance_name)
            value = pickle({feature_name: np.ndarray | str, ...})

        Args:
            instance_name (str): ``"<clip_name>/<key_frame>"``
            output (dict): ``{feature_name: value}`` where value is
                ``None``, ``str``, array-like, or ``torch.Tensor``.
        """
        self._image_keys.add(instance_name)

        lmdb_key = instance_name.encode("utf-8")
        lmdb_val = _serialize_dict(output)

        self._write_buffer.append((lmdb_key, lmdb_val))

        if len(self._write_buffer) >= self.write_frequency:
            self._flush_buffer()

    # ------------------------------------------------------------------
    # Read helpers (not in the HDF5 variant but handy for consumption)
    # ------------------------------------------------------------------
    @staticmethod
    def read_keys(lmdb_path):
        """
        Return the list of stored image keys from a closed database.

        Falls back to a full cursor scan if the ``__keys__`` index is
        missing (e.g. the process crashed before :meth:`collect`).

        Args:
            lmdb_path (str): Path to the ``.lmdb`` file.

        Returns:
            list[str]: Sorted image keys.
        """
        env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False)
        try:
            with env.begin() as txn:
                raw = txn.get(b"__keys__")
                if raw:
                    return pickle.loads(raw)
                # Fallback: scan all keys (handles crash before collect)
                keys = []
                cursor = txn.cursor()
                for key, _ in cursor:
                    k = key.decode("utf-8")
                    if k != "__keys__":
                        keys.append(k)
                return sorted(keys)
        finally:
            env.close()

    @staticmethod
    def get_env(lmdb_path):
        """
        Open an LMDB environment for reading.

        Args:
            lmdb_path (str): Path to the ``.lmdb`` file.
        Returns:
            lmdb.Environment: An open LMDB environment (caller is responsible for closing it).
        """
        return lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False)
    
    @staticmethod
    def read_features(lmdb_path, image_key, env=None):
        """
        Read all features for a given image key from a closed database.

        Args:
            lmdb_path (str): Path to the ``.lmdb`` file.
            image_key (str): The image key whose features to retrieve.

        Returns:
            dict: ``{feature_name: value}``
        """
        env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False)
        try:
            with env.begin() as txn:
                raw = txn.get(image_key.encode("utf-8"))
        finally:
            env.close()
        if raw is None:
            return {}
        return _deserialize_dict(raw)
    
    @staticmethod
    def read_features_from_env(env, image_key):
        """
        Read all features for a given image key from a closed database.

        Args:
            lmdb_path (str): Path to the ``.lmdb`` file.
            image_key (str): The image key whose features to retrieve.

        Returns:
            dict: ``{feature_name: value}``
        """
        with env.begin() as txn:
            raw = txn.get(image_key.encode("utf-8"))
        if raw is None:
            return {}
        return _deserialize_dict(raw)
    

    @staticmethod
    def read_single_feature(lmdb_path, image_key, feature_name):
        """
        Read a single feature for a given image key.

        Args:
            lmdb_path (str): Path to the ``.lmdb`` file.
            image_key (str): The image key.
            feature_name (str): The feature to retrieve.

        Returns:
            The deserialized value (``None``, ``str``, or ``np.ndarray``),
            or ``None`` if the key or feature is not found.
        """
        features = FeatureExtractionManagerLMDB.read_features(lmdb_path, image_key)
        return features.get(feature_name)
