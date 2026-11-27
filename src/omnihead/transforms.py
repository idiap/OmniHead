# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Torchvision-compatible transforms for the OmniHead video crop pipeline.

All transforms operate on a *sample dict* with at least an ``"images"`` key.
They are designed to be chained with ``torchvision.transforms.Compose``.

Inference pipeline (used by :mod:`omnihead.extraction_omnihead`)::

    BboxReshape(square=True, ratio=0.1)
    → ToImage()
    → Crop(output_size=224)
    → Concatenate()
    → ToTensor()
    → Normalize(mean=IMG_MEAN, std=IMG_STD)

Training-only transforms (:class:`BboxRandomJitter`, :class:`CropRandomResize`,
:class:`HorizontalFlip`, :class:`ColorJitter`, :class:`RandomGaussianBlur`)
are included for completeness but are **not** used during inference.
"""

from typing import Optional, Tuple, Union

import numpy as np
import torch
import torchvision.transforms.v2 as tf
from torchvision.ops import box_convert
from torchvision.transforms import Compose  # re-exported for convenience


# ---------------------------------------------------------------------------
# Bounding-box reshape helpers
# ---------------------------------------------------------------------------

def reshape_bbox_adjust_top(
    bbox: torch.Tensor,
    ratio: float = 0.0,
    square: bool = True,
) -> torch.Tensor:
    """Expand a bounding box by *ratio* while anchoring the top edge.

    The box is widened and talled symmetrically in x and with a slight upward
    bias in y (7 % of the padded height) so that the top of the head is more
    likely to be included after padding.

    Parameters
    ----------
    bbox:
        Bounding boxes in xyxy format, shape ``(N, 4)``.
    ratio:
        Fractional expansion applied to each side (e.g. 0.1 → +10 %).
    square:
        If ``True``, make both sides equal to ``max(w, h) * (1 + ratio)``.

    Returns
    -------
    torch.Tensor
        Expanded bounding boxes in xyxy format, shape ``(N, 4)``.
    """
    bbox_x_middle = (bbox[:, 0:1] + bbox[:, 2:3]) / 2
    bbox_xymin = bbox[:, :2]
    bbox_xywh = box_convert(bbox, in_fmt="xyxy", out_fmt="xywh")

    if square:
        sizes = torch.max(bbox_xywh[:, 2:], dim=1).values
        sizes = torch.stack([sizes, sizes], dim=1)
    else:
        sizes = bbox_xywh[:, 2:]

    sizes = sizes * (1 + ratio)
    bbox_xmin = bbox_x_middle - sizes[:, 0:1] / 2

    if ratio > 0.0:
        # Shift y upward by 7 % of the padded height to capture the top of the head.
        bbox_ymin = bbox_xymin[:, 1:2] - sizes[:, 1:2] * ratio * 0.07
    else:
        bbox_ymin = bbox_xymin[:, 1:2]

    bbox_new = torch.cat([bbox_xmin, bbox_ymin, sizes], dim=1)
    return box_convert(bbox_new, in_fmt="xywh", out_fmt="xyxy")


def reshape_bbox_adjust_center(
    bbox: torch.Tensor,
    ratio: float = 0.0,
    square: bool = True,
) -> torch.Tensor:
    """Expand a bounding box symmetrically around its centre.

    Parameters
    ----------
    bbox:
        Bounding boxes in xyxy format, shape ``(N, 4)``.
    ratio:
        Fractional expansion applied uniformly on all sides.
    square:
        If ``True``, make both sides equal to ``max(w, h) * (1 + ratio)``.

    Returns
    -------
    torch.Tensor
        Expanded bounding boxes in xyxy format, shape ``(N, 4)``.
    """
    bbox_cxcywh = box_convert(bbox, in_fmt="xyxy", out_fmt="cxcywh")

    if square:
        sizes = torch.max(bbox_cxcywh[:, 2:], dim=1).values
        sizes = torch.stack([sizes, sizes], dim=1)
    else:
        sizes = bbox_cxcywh[:, 2:]

    bbox_cxcywh[:, 2:] = sizes * (1 + ratio)
    return box_convert(bbox_cxcywh, in_fmt="cxcywh", out_fmt="xyxy")


# ---------------------------------------------------------------------------
# Inference transforms
# ---------------------------------------------------------------------------

class BboxReshape:
    """Expand and optionally square the head bounding box in a sample dict.

    The expanded box is stored back under ``sample["head_bbox"]``.

    Parameters
    ----------
    square:
        If ``True`` (default), force the box to be square using
        ``max(width, height)`` as the side length.
    ratio:
        Fractional padding to add around the box (e.g. 0.1 → 10 % on each
        side).  Default 0.0 (no padding).
    adjust_top:
        If ``True`` (default), use :func:`reshape_bbox_adjust_top` which
        biases expansion slightly upward to better capture the top of the
        head.  If ``False``, use symmetric centre-based expansion.
    """

    def __init__(
        self,
        square: bool = True,
        ratio: float = 0.0,
        adjust_top: bool = True,
    ) -> None:
        self.square = square
        self.ratio = ratio
        self.adjust_top = adjust_top

    def __call__(self, sample: dict) -> dict:
        bbox = sample["head_bbox"]
        if not isinstance(bbox, torch.Tensor):
            bbox = torch.tensor(np.array(bbox))

        if self.adjust_top:
            sample["head_bbox"] = reshape_bbox_adjust_top(bbox, ratio=self.ratio, square=self.square)
        else:
            sample["head_bbox"] = reshape_bbox_adjust_center(bbox, ratio=self.ratio, square=self.square)
        return sample


class Crop:
    """Crop and resize each image in the sample to a fixed output size.

    Uses the bounding box stored in ``sample["head_bbox"]`` (xyxy format) to
    define the crop region.  Each frame is resized to ``output_size`` using
    antialiased bilinear interpolation.

    Parameters
    ----------
    output_size:
        Target spatial resolution as ``(H, W)`` or a single int for a square.
    """

    def __init__(self, output_size: Union[int, Tuple[int, int]]) -> None:
        if isinstance(output_size, int):
            self.output_size = (output_size, output_size)
        else:
            assert len(output_size) == 2
            self.output_size = tuple(output_size)

    def __call__(self, sample: dict) -> dict:
        head_bbox = box_convert(sample["head_bbox"], in_fmt="xyxy", out_fmt="xywh")
        head_bbox = head_bbox.to(torch.int16)

        sample["images"] = [
            tf.functional.resized_crop(
                img,
                top=head_bbox[i, 1],
                left=head_bbox[i, 0],
                height=head_bbox[i, 3],
                width=head_bbox[i, 2],
                size=self.output_size,
                antialias=True,
            )
            for i, img in enumerate(sample["images"])
        ]
        return sample


class ToImage:
    """Convert each PIL image / array in ``sample["images"]`` to a uint8 tensor.

    Uses ``torchvision.transforms.v2.functional.to_image`` followed by dtype
    casting to ensure values are in the ``[0, 255]`` uint8 range regardless of
    the input type.
    """

    def __call__(self, sample: dict) -> dict:
        sample["images"] = [
            tf.functional.to_dtype(tf.functional.to_image(img), dtype=torch.uint8, scale=True)
            for img in sample["images"]
        ]
        return sample


class Concatenate:
    """Stack the list of frame tensors in ``sample["images"]`` along a new axis 0.

    After this transform ``sample["images"]`` is a single tensor of shape
    ``(T, C, H, W)``.
    """

    def __call__(self, sample: dict) -> dict:
        sample["images"] = torch.stack(sample["images"], dim=0)
        return sample


class ToTensor:
    """Cast ``sample["images"]`` from uint8 ``[0, 255]`` to float32 ``[0, 1]``."""

    def __call__(self, sample: dict) -> dict:
        sample["images"] = tf.functional.to_dtype(sample["images"], dtype=torch.float32, scale=True)
        return sample


class Normalize:
    """Normalise ``sample["images"]`` by subtracting mean and dividing by std.

    Parameters
    ----------
    mean:
        Per-channel mean (e.g. ImageNet ``[0.485, 0.456, 0.406]``).
    std:
        Per-channel standard deviation (e.g. ImageNet ``[0.229, 0.224, 0.225]``).
    """

    def __init__(self, mean, std) -> None:
        self.mean = mean
        self.std = std

    def __call__(self, sample: dict) -> dict:
        sample["images"] = tf.functional.normalize(sample["images"], self.mean, self.std)
        return sample


# ---------------------------------------------------------------------------
# Training-only transforms (not used during inference)
# ---------------------------------------------------------------------------

class BboxRandomJitter:
    """Randomly jitter the bounding-box centre (training augmentation).

    The same jitter offset is applied to all frames in the window according
    to the current ``sample["bbox_strategy"]``:

    ``"fixed_center"``
        A single offset (proportional to the centre-frame box size) is applied
        to all boxes.
    ``"followed"``
        An independent, per-frame offset is applied.

    Parameters
    ----------
    jitter_ratio:
        Maximum jitter as a fraction of the box size (must be in ``[0, 1]``).
    p:
        Probability of applying the jitter (default 0.5).
    """

    def __init__(self, jitter_ratio: float = 0.1, p: float = 0.5) -> None:
        assert 0.0 <= jitter_ratio <= 1.0, "jitter_ratio must be in [0, 1]."
        self.jitter_ratio = jitter_ratio
        self.p = p

    def __call__(self, sample: dict) -> dict:
        if torch.rand(1) >= self.p:
            return sample

        bbox = sample["head_bbox"]
        if not isinstance(bbox, torch.Tensor):
            bbox = torch.tensor(np.array(bbox)).to(torch.int16)

        bbox_cxcywh = box_convert(bbox, in_fmt="xyxy", out_fmt="cxcywh")
        sizes = torch.max(bbox_cxcywh[:, 2:], dim=1).values

        strategy = sample.get("bbox_strategy", "fixed_center")
        if strategy == "fixed_center":
            nb_box = bbox.size(0)
            jitter = sizes[nb_box // 2] * self.jitter_ratio * (torch.rand(2) * 2 - 1)
            bbox_cxcywh[:, :2] += jitter
        elif strategy == "followed":
            jitter = (sizes * self.jitter_ratio).unsqueeze(1) * (torch.rand(bbox.size(0), 2) * 2 - 1)
            bbox_cxcywh[:, :2] += jitter
        else:
            raise ValueError(f"Unknown bbox_strategy: '{strategy}'")

        sample["head_bbox"] = box_convert(bbox_cxcywh, in_fmt="cxcywh", out_fmt="xyxy")
        return sample


class CropRandomResize:
    """Crop according to the head bbox then apply a random resized crop (training).

    Combines a fixed head-crop (matching :class:`Crop`) with
    ``RandomResizedCrop`` for scale/ratio augmentation.

    Parameters
    ----------
    output_size:
        Target spatial resolution (int or ``(H, W)``).
    scale:
        Range of area fraction for ``RandomResizedCrop`` (default ``(0.8, 1.0)``).
    ratio:
        Aspect-ratio range for ``RandomResizedCrop`` (default ``(3/4, 4/3)``).
    """

    def __init__(
        self,
        output_size: Union[int, Tuple[int, int]] = 224,
        scale: Tuple[float, float] = (0.8, 1.0),
        ratio: Tuple[float, float] = (3 / 4, 4 / 3),
    ) -> None:
        if isinstance(output_size, int):
            self.output_size = (output_size, output_size)
        else:
            self.output_size = tuple(output_size)
        self.tf_random_resize = tf.RandomResizedCrop(output_size, scale=scale, ratio=ratio, antialias=True)

    def __call__(self, sample: dict) -> dict:
        head_bbox = box_convert(sample["head_bbox"], in_fmt="xyxy", out_fmt="xywh").to(torch.int16)
        i, j, h, w = self.tf_random_resize.get_params(
            torch.zeros(3, self.output_size[0], self.output_size[1]),
            scale=self.tf_random_resize.scale,
            ratio=self.tf_random_resize.ratio,
        )
        sample["images"] = [
            tf.functional.resized_crop(
                tf.functional.resized_crop(
                    img,
                    top=head_bbox[p, 1], left=head_bbox[p, 0],
                    height=head_bbox[p, 3], width=head_bbox[p, 2],
                    size=self.output_size, antialias=True,
                ),
                top=i, left=j, height=h, width=w,
                size=self.output_size, antialias=True,
            )
            for p, img in enumerate(sample["images"])
        ]
        return sample


class HorizontalFlip:
    """Randomly flip the image sequence and adjust gaze/pose annotations (training).

    When a flip is applied, the following ``sample`` keys are updated:

    * ``"images"`` — horizontally flipped.
    * ``"gaze"`` — x-component sign-flipped.
    * ``"head_pose_matrix"`` — rotation matrix adjusted via
      ``R_flip @ R @ R_flip``.
    * ``"landmarks"`` — x-coordinates reflected.
    * ``"vertices"`` — x-coordinates negated (mask zeroed due to reflection
      ambiguity).

    Parameters
    ----------
    p:
        Probability of applying the flip (default 0.5).
    """

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sample: dict) -> dict:
        if torch.rand(1) >= self.p:
            return sample

        sample["images"] = tf.functional.hflip(sample["images"])
        image_size = sample["images"][0].shape[-1]

        if "gaze" in sample:
            gaze = sample["gaze"]
            if gaze.size(1) == 2:
                sample["gaze"] = gaze * torch.tensor([-1.0, 1.0])
            else:
                sample["gaze"] = gaze * torch.tensor([-1.0, 1.0, 1.0])

        if "head_pose_matrix" in sample:
            R_flip = torch.tensor([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]).unsqueeze(0)
            R = sample["head_pose_matrix"]  # (T, 3, 3)
            t = R.size(0)
            R_flip = R_flip.expand(t, -1, -1)
            sample["head_pose_matrix"] = torch.bmm(R_flip, torch.bmm(R, R_flip))

        if "landmarks" in sample:
            sample["landmarks"][:, :, 0] = image_size - sample["landmarks"][:, :, 0]

        if "vertices" in sample:
            sample["vertices_mask"] = sample["vertices_mask"].zero_()
            sample["vertices"][:, :, 0] *= -1.0

        return sample


class ColorJitter:
    """Randomly adjust brightness, contrast, saturation, and hue (training).

    Parameters
    ----------
    brightness:
        ``(min, max)`` range for the brightness factor.
    contrast:
        ``(min, max)`` range for the contrast factor.
    saturation:
        ``(min, max)`` range for the saturation factor.
    hue:
        ``(min, max)`` range for the hue shift, or ``None`` to skip.
    p:
        Probability of applying any colour augmentation (default 0.5).
    """

    def __init__(
        self,
        brightness: Tuple[float, float] = (0.5, 1.5),
        contrast: Tuple[float, float] = (0.5, 1.5),
        saturation: Tuple[float, float] = (0.0, 1.5),
        hue: Optional[Tuple[float, float]] = None,
        p: float = 0.5,
    ) -> None:
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.p = p

    def __call__(self, sample: dict) -> dict:
        if torch.rand(1) > self.p:
            return sample

        images = sample["images"]
        # Skip augmentation on blank frames.
        if np.array(images).sum() == 0:
            return sample

        bf = torch.empty(1).uniform_(*self.brightness).item() if self.brightness else None
        cf = torch.empty(1).uniform_(*self.contrast).item() if self.contrast else None
        sf = torch.empty(1).uniform_(*self.saturation).item() if self.saturation else None
        hf = torch.empty(1).uniform_(*self.hue).item() if self.hue else None

        for fn_id in torch.randperm(4).tolist():
            if fn_id == 0 and bf is not None:
                images = tf.functional.adjust_brightness(images, bf)
            elif fn_id == 1 and cf is not None:
                images = tf.functional.adjust_contrast(images, cf)
            elif fn_id == 2 and sf is not None:
                images = tf.functional.adjust_saturation(images, sf)
            elif fn_id == 3 and hf is not None:
                images = tf.functional.adjust_hue(images, hf)

        sample["images"] = images
        return sample


class RandomGaussianBlur:
    """Apply random Gaussian blur to the image sequence (training).

    Parameters
    ----------
    radius:
        Maximum kernel half-size.  The kernel size is chosen uniformly in
        ``[1, radius)`` and rounded up to the nearest odd integer.
    sigma:
        ``(min, max)`` range for the Gaussian standard deviation.
    p:
        Probability of applying blur (default 0.5).
    """

    def __init__(
        self,
        radius: int = 4,
        sigma: Tuple[float, float] = (0.2, 2.0),
        p: float = 0.5,
    ) -> None:
        self.radius = radius
        self.sigma = sigma
        self.p = p

    def __call__(self, sample: dict) -> dict:
        if torch.rand(1) >= self.p:
            return sample
        kernel_size = torch.randint(1, self.radius, (1,)).item() * 2 + 1
        sample["images"] = tf.functional.gaussian_blur(sample["images"], kernel_size, self.sigma)
        return sample
