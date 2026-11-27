# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Dataset utilities for OmniHead video feature extraction.

Provides:
- ``TransformBase`` / ``BaseAnnotation`` — pluggable per-frame annotation loaders.
- ``AnnotationLMDB``, ``AnnotationPickle``, ``AnnotationNPY`` — concrete annotation
  backends backed by LMDB, pickle, or NumPy ``.npy`` files.
- ``VideoDataset`` — PyTorch ``Dataset`` that serves sliding-window video clips
  centred on each frame key, with optional head-bbox and annotation loading.
"""

import json
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from omnihead.extraction.extraction_manager_lmdb import FeatureExtractionManagerLMDB
from omnihead.video_reader import VideoReader


# ---------------------------------------------------------------------------
# Frame-window helpers
# ---------------------------------------------------------------------------

def groupby_clip(frames_key: List[str]) -> Dict[str, List[str]]:
    """Group frame keys by their clip prefix (first 13 characters).

    Parameters
    ----------
    frames_key:
        Iterable of frame keys, e.g. ``["clip_00015839_frame_...", ...]``.

    Returns
    -------
    dict
        ``{clip_id: sorted_frame_keys_list}``
    """
    grouped_frames: Dict[str, List[str]] = {}
    for frame_key in tqdm(frames_key, desc="Grouping frames by clip"):
        clip_id = frame_key[:13]  # e.g. "clip_00015839"
        grouped_frames.setdefault(clip_id, []).append(frame_key)
    for clip in grouped_frames:
        grouped_frames[clip].sort()
    return grouped_frames


def create_window(frame: int, window_size: int, window_stride: int) -> np.ndarray:
    """Return the frame indices for a temporal window centred on *frame*.

    For an **odd** window size, the anchor frame sits at position
    ``window_size // 2`` (0-indexed).  For an **even** window size, the anchor
    is at position ``(window_size // 2) - 1`` — i.e. slightly left of centre,
    matching the convention used during training.

    Parameters
    ----------
    frame:
        1-indexed frame number of the anchor frame.
    window_size:
        Total number of frames in the window.
    window_stride:
        Temporal stride (in frames) between consecutive window elements.

    Returns
    -------
    np.ndarray
        Array of ``window_size`` frame indices (1-indexed, same space as *frame*).
    """
    if window_size % 2 == 1:
        window_min = frame - (window_size // 2) * window_stride
        window_max = frame + ((window_size // 2) + 1) * window_stride
    else:
        window_min = frame - ((window_size - 1) // 2) * window_stride
        window_max = frame + (((window_size - 1) // 2) + 1) * window_stride + 1
    return np.arange(window_min, window_max, window_stride)


# ---------------------------------------------------------------------------
# Annotation transforms
# ---------------------------------------------------------------------------

class TransformBase:
    """Callable annotation transform that fetches one feature from a data source.

    The transform is lazily wired to a data-getter via :meth:`set_getter`.
    When called with an ``image_key`` it retrieves the value for
    ``in_feature_key``, falls back to ``invalide_value`` when the key is
    missing or contains the sentinel ``-999``, and returns a dict keyed by
    ``out_feature_key`` (or a bare tensor when ``out_feature_key`` is ``None``).

    Parameters
    ----------
    in_feature_key:
        The feature name to look up in the data source.
    out_feature_key:
        The key under which to store the result in the returned dict.
        If ``None`` the raw tensor is returned directly.
    invalide_value:
        Fallback numpy array used when the data is missing or invalid.
    """

    def __init__(
        self,
        in_feature_key: Optional[str] = None,
        out_feature_key: Optional[str] = None,
        invalide_value: Optional[np.ndarray] = None,
    ) -> None:
        self.in_feature_key = in_feature_key
        self.out_feature_key = out_feature_key
        self.invalide_value = invalide_value
        self.get_data = None  # set via set_getter() before use

    def set_getter(self, get_data) -> None:
        """Wire the data-getter function (called by :class:`BaseAnnotation`).

        Parameters
        ----------
        get_data:
            Callable ``(image_key: str, feature_key: str) -> np.ndarray | None``.
        """
        self.get_data = get_data

    def __call__(self, image_key: str):
        """Retrieve and return the feature for *image_key*.

        Parameters
        ----------
        image_key:
            Frame key, e.g. ``"frame_00000042"``.

        Returns
        -------
        dict or torch.Tensor
            A ``{out_feature_key: tensor}`` dict, or a bare tensor when
            ``out_feature_key`` is ``None``.

        Raises
        ------
        RuntimeError
            If the getter has not been set via :meth:`set_getter`.
        """
        if self.get_data is None:
            raise RuntimeError(
                "TransformBase.get_data is not set. "
                "Call set_getter() before using this transform."
            )

        data = self.get_data(image_key, self.in_feature_key)

        if data is None or np.any(np.asarray(data) == -999):
            tensor = torch.from_numpy(self.invalide_value.copy())[None]
        else:
            tensor = torch.from_numpy(data.copy())[None]

        return {self.out_feature_key: tensor} if self.out_feature_key is not None else tensor


# ---------------------------------------------------------------------------
# Annotation backends
# ---------------------------------------------------------------------------

class BaseAnnotation:
    """Abstract base class for per-frame annotations stored in various formats.

    Subclasses implement :meth:`_init_db` (lazy open) and :meth:`get_data`
    (key lookup).  The public entry point is :meth:`get_item`, which
    processes a sequence of frame keys and stacks the results into tensors.

    Parameters
    ----------
    file_path:
        Path to the annotation file (LMDB, pickle, or ``.npy``).
    transform:
        A :class:`TransformBase` instance whose getter is wired to
        :meth:`get_data` in ``__init__``.
    """

    def __init__(
        self,
        file_path: str,
        transform: TransformBase = None,
    ) -> None:
        self.file_path = file_path
        self.transform = transform
        self.file = None

        if self.transform is not None:
            self.transform.set_getter(self.get_data)

    def _init_db(self) -> None:
        """Open the backing store lazily (once per DataLoader worker).

        Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement _init_db().")

    def get_data(self, image_key: str, feature_key: str) -> Optional[np.ndarray]:
        """Retrieve a feature array from the backing store.

        Parameters
        ----------
        image_key:
            Frame key identifying the sample.
        feature_key:
            Name of the feature to retrieve.

        Returns
        -------
        np.ndarray or None
            The feature array, or ``None`` when the key is absent.
        """
        raise NotImplementedError("Subclasses must implement get_data().")

    def get_item(self, keys: List[str]) -> Dict[str, torch.Tensor]:
        """Retrieve and stack annotations for a sequence of frame keys.

        Parameters
        ----------
        keys:
            Ordered list of frame keys corresponding to one temporal window.

        Returns
        -------
        dict
            ``{feature_name: tensor}`` with the temporal dimension as the
            first axis (shape ``[T, ...]``).
        """
        self._init_db()
        items = [self.transform(key) for key in keys]
        # Convert list-of-dicts to dict-of-tensors
        merged = {k: [d[k] for d in items] for k in items[0].keys()}
        return {k: torch.concat(v, dim=0) for k, v in merged.items()}


class AnnotationLMDB(BaseAnnotation):
    """Annotation backend backed by an LMDB database.

    The database is opened lazily (once per DataLoader worker) so that
    file handles are not shared across processes.

    Parameters
    ----------
    file_path:
        Path to the ``.lmdb`` file.
    transform:
        Transform applied to each retrieved feature.
    """

    def __init__(self, file_path: str, transform: TransformBase = None) -> None:
        super().__init__(file_path, transform)

    def _init_db(self) -> None:
        if self.file is None:
            self.file = FeatureExtractionManagerLMDB.get_env(self.file_path)

    def get_data(self, image_key: str, feature_key: str) -> Optional[np.ndarray]:
        data = FeatureExtractionManagerLMDB.read_features_from_env(self.file, image_key)
        if not data:
            return None
        if feature_key not in data:
            raise KeyError(
                f"Feature key '{feature_key}' not found for image key '{image_key}'."
            )
        return data[feature_key]

    def __del__(self) -> None:
        if self.file is not None:
            self.file.close()


class AnnotationPickle(BaseAnnotation):
    """Annotation backend backed by a Python pickle file.

    Parameters
    ----------
    file_path:
        Path to the ``.pkl`` file.  Expected format:
        ``{image_key: {feature_key: value}}``.
    transform:
        Transform applied to each retrieved feature.
    """

    def __init__(self, file_path: str, transform: TransformBase = None) -> None:
        super().__init__(file_path, transform)

    def _init_db(self) -> None:
        import pickle
        if self.file is None:
            with open(self.file_path, "rb") as f:
                self.file = pickle.load(f)

    def get_data(self, image_key: str, feature_key: str) -> Optional[np.ndarray]:
        data = self.file[image_key].get(feature_key, None)
        if data is None:
            return None
        return data if isinstance(data, np.ndarray) else np.array(data)

    def __del__(self) -> None:
        if self.file is not None:
            del self.file


class AnnotationNPY(BaseAnnotation):
    """Annotation backend backed by a NumPy ``.npy`` file.

    The file is expected to contain a pickled dict with the structure
    ``{image_key: {feature_key: value}}``, as produced by
    :func:`omnihead.extraction_head_tracks.save_tracks`.

    Parameters
    ----------
    file_path:
        Path to the ``.npy`` file.
    transform:
        Transform applied to each retrieved feature.
    """

    def __init__(self, file_path: str, transform: TransformBase = None) -> None:
        super().__init__(file_path, transform)

    def _init_db(self) -> None:
        if self.file is None:
            self.file = np.load(self.file_path, allow_pickle=True).item()

    def get_data(self, image_key: str, feature_key: str) -> Optional[np.ndarray]:
        if image_key not in self.file:
            return None
        data = self.file[image_key].get(feature_key, None)
        if data is None:
            return None
        return data if isinstance(data, np.ndarray) else np.array(data)

    def __del__(self) -> None:
        if self.file is not None:
            del self.file


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class VideoDataset(Dataset):
    """PyTorch Dataset that serves temporal sliding-window clips for OmniHead.

    For each frame key the dataset builds a window of ``window_size`` frames
    (strided to approximate the training FPS) and loads the corresponding
    video frames plus any additional per-frame annotations.  Out-of-range or
    missing frames are filled with zero arrays of shape ``(224, 224, 3)``.

    Parameters
    ----------
    image_keys:
        Ordered list of anchor frame keys (e.g. ``["frame_00000001", ...]``).
        Each key is the centre of one temporal window.
    video_path:
        Path to the source video file.  Mutually exclusive with
        ``images_path`` — one of the two must be provided.
    images_path:
        Path to a JSON file mapping frame keys to image paths
        (``{image_key: /path/to/image.jpg}``).  Requires ``fps``.
    fps:
        Video frame-rate.  Required when ``images_path`` is used.
    window_size:
        Number of frames in each temporal window (default 16).
    bbox_strategy:
        How to assign head bounding boxes across the window.

        ``"fixed_center"`` (default)
            Use the bbox of the centre frame for all frames in the window.
        ``"followed"``
            Use each frame's own bbox, following the head over time.
        ``"fixed_pair"``
            Pair adjacent frames (even index uses own bbox, odd uses previous).
    transforms:
        Torchvision-compatible transform pipeline applied to each sample dict.
    additional_annotation:
        List of :class:`BaseAnnotation` objects whose outputs are merged into
        each sample dict.
    """

    def __init__(
        self,
        image_keys: List[str],
        video_path: Optional[str] = None,
        images_path: Optional[str] = None,
        fps: Optional[float] = None,
        window_size: int = 16,
        bbox_strategy: str = "fixed_center",
        transforms=None,
        additional_annotation: Optional[List[BaseAnnotation]] = None,
    ) -> None:
        if video_path is None and images_path is None:
            raise ValueError("Either video_path or images_path must be provided.")

        self.video_path = video_path
        self.image_folder = images_path
        self.image_keys = image_keys
        self.image_key_set = set(self.image_keys)

        if self.video_path:
            vr = VideoReader(self.video_path)
            self.fps = vr.get_avg_fps()
            del vr
        else:
            if fps is None:
                raise ValueError("fps must be provided when using images_path.")
            self.fps = fps
            with open(self.image_folder, "r") as f:
                self.images_path = json.load(f)
            image_path_key = set(self.images_path.keys())
            missing = self.image_key_set - image_path_key
            if missing:
                raise ValueError(
                    f"{len(missing)} image key(s) not found in images_path JSON. "
                    f"First missing: {next(iter(missing))!r}"
                )

        self.additional_annotation: List[BaseAnnotation] = additional_annotation or []

        # Adapt temporal stride to approximate the 15 fps training condition.
        if self.fps < 15:
            self.window_stride = 1
        elif self.fps < 35:
            self.window_stride = 2
        else:
            self.window_stride = 3

        self.transforms = transforms
        self.window_size = window_size
        self.bbox_strategy = bbox_strategy

    def __len__(self) -> int:
        return len(self.image_keys)

    @staticmethod
    def image_key_parser(image_key: str) -> Dict[str, int]:
        """Parse a frame key of the form ``"frame_XXXXXXXX"`` into its components.

        Parameters
        ----------
        image_key:
            Frame key string, e.g. ``"frame_00000042"``.

        Returns
        -------
        dict
            ``{"frame": <int>}``
        """
        parts = image_key.split("_")
        return {"frame": int(parts[1])}

    @lru_cache(maxsize=1)
    def _get_vr(self, path: str) -> VideoReader:
        """Return a cached :class:`VideoReader` for *path* (one per worker)."""
        return VideoReader(path)

    def _get_head_bbox(self, sample: dict, window_length: int) -> List:
        """Select head bounding boxes for each frame in the window.

        Applies the current :attr:`bbox_strategy` to assign a bounding box
        to every frame position in the temporal window.

        Parameters
        ----------
        sample:
            The partially-constructed sample dict; must contain ``"head_bbox"``.
        window_length:
            Number of frames in the window.

        Returns
        -------
        list
            One bounding box (tensor) per frame position.

        Raises
        ------
        ValueError
            For unknown ``bbox_strategy`` values.
        """
        if self.bbox_strategy == "fixed_center":
            centre = (self.window_size // 2) - 1
            return [sample["head_bbox"][centre] for _ in range(window_length)]

        if self.bbox_strategy == "fixed_pair":
            bboxes = []
            for i in range(window_length):
                bboxes.append(sample["head_bbox"][i if i % 2 == 0 else i - 1])
            return bboxes

        if self.bbox_strategy == "followed":
            return sample["head_bbox"]

        raise ValueError(f"Unknown bbox_strategy: '{self.bbox_strategy!r}'")

    def __getitem__(self, idx: int) -> dict:
        """Return one sample: a temporal window of frames + annotations.

        Parameters
        ----------
        idx:
            Index into :attr:`image_keys`.

        Returns
        -------
        dict
            Keys include ``"images"`` (``[T, C, H, W]`` tensor after
            transforms), ``"frame_key"`` (anchor key string), and any keys
            contributed by :attr:`additional_annotation`.
        """
        frame_key = self.image_keys[idx]
        frame_num = VideoDataset.image_key_parser(frame_key)["frame"]

        sequence_frame = create_window(frame_num, self.window_size, self.window_stride)
        frame_key_sequence = [
            frame_key.replace(f"frame_{frame_num:08d}", f"frame_{f:08d}")
            for f in sequence_frame
        ]
        valid_frame = [k in self.image_key_set for k in frame_key_sequence]

        sample: dict = {}

        if self.video_path:
            vr = self._get_vr(self.video_path)
            # Collect only valid frame indices (VideoReader is 0-indexed).
            valid_indices = [
                f - 1 for f, valid in zip(sequence_frame, valid_frame) if valid
            ]
            frames = vr[valid_indices]
            images = []
            valid_count = 0
            for valid in valid_frame:
                if valid:
                    images.append(frames[valid_count])
                    valid_count += 1
                else:
                    images.append(np.zeros((224, 224, 3), dtype=np.uint8))
            sample["images"] = images
        else:
            sample["images"] = [
                np.array(Image.open(self.images_path[fk]).convert("RGB"), copy=True)
                if valid else np.zeros((224, 224, 3), dtype=np.uint8)
                for fk, valid in zip(frame_key_sequence, valid_frame)
            ]

        for annotation in self.additional_annotation:
            sample.update(annotation.get_item(frame_key_sequence))

        sample["bbox_strategy"] = self.bbox_strategy
        sample["frame_key"] = frame_key

        if "head_bbox" in sample:
            sample["head_bbox"] = self._get_head_bbox(sample, len(frame_key_sequence))

        sample = self.transforms(sample)
        return sample
