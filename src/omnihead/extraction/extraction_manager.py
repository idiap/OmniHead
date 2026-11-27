# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

import os
from abc import ABC, abstractmethod

import numpy as np
import torch


# --------------------------------------------------------
# Utils
# --------------------------------------------------------
def to_numpy(tensor):
    """Convert a tensor (numpy, torch, or other) to a numpy array."""
    if isinstance(tensor, np.ndarray):
        return tensor
    elif torch.is_tensor(tensor):
        return tensor.detach().cpu().numpy()
    return tensor


# --------------------------------------------------------
# BaseFeatureExtractionManager (Abstract)
# --------------------------------------------------------
class BaseFeatureExtractionManager(ABC):
    """
    Abstract base class for feature extraction managers.

    Concrete subclasses must implement:
        - :meth:`on_init`  – open / create the storage backend.
        - :meth:`collect`  – flush & close the storage backend.
        - :meth:`dump`     – persist features for a single instance.

    Shared logic (directory creation, naming conventions, batch-size
    inference, instance-name decoding, failed-frame logging) is
    implemented here so that every backend stays consistent.

    Parameters
    ----------
    cfg : namespace
        Configuration object with at least ``output_dir`` and
        ``feature_name`` attributes.
    """

    def __init__(self, 
                 output_dir,
                 file_name, **kwargs):

        # check if cfg.output_dir is a directory
        self.output_path = output_dir
        self.file_name = file_name

        # Subclasses may declare extra attributes before calling on_init.
        self.on_init()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _makedir(path, exist_ok=True):
        """Create a directory (and parents) if it does not exist."""
        os.makedirs(path, exist_ok=exist_ok)
        return path

    @staticmethod
    def _get_batch_size(inp):
        """Infer the batch size from a list, Tensor, or ndarray."""
        if isinstance(inp, list):
            return len(inp)
        elif isinstance(inp, torch.Tensor):
            return inp.shape[0]
        elif isinstance(inp, np.ndarray):
            return inp.shape[0]
        else:
            raise NotImplementedError("Cannot determine batch size")

    @staticmethod
    def decode_instance_name(instance_name):
        """
        Decode the components of an instance name.

        Args:
            instance_name (str): ``"<clip_name>/<key_frame>"``.

        Returns:
            tuple: ``(clip_name, key_frame)``
        """
        parts = instance_name.split("/")
        clip_name = parts[0]
        key_frame = parts[1]
        return clip_name, key_frame

    # ------------------------------------------------------------------
    # Failed-frame logging (shared by all backends)
    # ------------------------------------------------------------------
    def _init_failed_file(self):
        """Create the failed-frames file if it does not already exist."""
        if not os.path.exists(self.failed_frames_file):
            with open(self.failed_frames_file, "w"):
                pass

    def dump_failed(self, frame_index):
        """
        Append a frame identifier to the failed-frames file.

        Args:
            frame_index: The identifier of the failed frame.
        """
        with open(self.failed_frames_file, "a") as f:
            f.write(f"{frame_index}\n")

    # ------------------------------------------------------------------
    # Abstract interface – must be implemented by every backend
    # ------------------------------------------------------------------
    @abstractmethod
    def on_init(self):
        """Initialise the storage backend (called at the end of ``__init__``)."""
        ...

    @abstractmethod
    def collect(self):
        """Flush pending writes, close the storage backend, and release resources."""
        ...

    @abstractmethod
    def dump(self, instance_name, output):
        """
        Persist the extracted features for a single instance.

        Args:
            instance_name (str): ``"<clip_name>/<key_frame>"``
            output (dict): ``{feature_name: value}`` mapping.
        """
        ...
