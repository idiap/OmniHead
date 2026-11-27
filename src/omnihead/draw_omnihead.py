# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

"""OmniHead prediction visualisation on video.

Reads per-frame predictions from an LMDB produced by
:mod:`omnihead.extraction_omnihead`, crops the tracked head region, overlays a
gaze arrow (or sphere inset), and renders scrolling probability traces for the
four main task groups into a side-by-side MP4.

Output layout::

    +------------------+----------------------------------+
    |                  | Facial Expression                |
    |   Head crop      +----------------------------------+
    |  (square)        | Action Units                     |
    |  with gaze       +----------------------------------+
    |  arrow           | Valence / Arousal                |
    |  + inset circle  +----------------------------------+
    |                  | Head Gesture                     |
    |                  +----------------------------------+
    |                  | Blink / Saccade                  |
    +------------------+----------------------------------+
         out_height          out_height × 1.0

Public API
----------
* :func:`draw_omnihead` — main entry point.
* :func:`load_omnihead_lmdb` — load all predictions from an LMDB into a dict.
"""

import argparse
import logging
import os
from typing import Dict, Optional, Tuple

import cv2
import lmdb
import numpy as np
from tqdm import tqdm

from omnihead.extraction.extraction_manager_lmdb import (
    FeatureExtractionManagerLMDB,
    _deserialize_dict,
)
from omnihead.video_reader import remux_to_h264

logger = logging.getLogger(__name__)

# ── Labels ─────────────────────────────────────────────────────────────────────

_HEAD_GESTURE_LABELS = ["None", "Nod", "Shake", "Tilt", "Turn", "Up_down"]
_EXPRESSION_LABELS   = ["Neutral", "Anger", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Other"]
_BLINK_LABELS        = ["No Blink", "Blink"]
_SACCADE_LABELS      = ["No Saccade", "Saccade"]
_VA_LABELS           = ["Valence", "Arousal"]
_AU_LABELS           = [
    "inner brow raiser",
    "outer brow raiser",
    "brow lowerer",
    "cheek raiser",
    "lid tightener",
    "upper lip raiser",
    "lip corner puller",
    "lip corner depressor",
    "lip tightener",
    "lip pressor",
    "lips part",
    "jaw drop",
]

# The 6 action units rendered in the visualization panel — selected for their
# strong correlation with major facial expressions and broad anatomical coverage.
_AU_SELECTED = [
    "inner brow raiser",   # index  0 — sadness, worry
    "brow lowerer",        # index  2 — anger, concentration
    "cheek raiser",        # index  3 — genuine happiness (Duchenne smile)
    "lip corner puller",  # index  6 — smile / happiness
    "lips part",          # index 10 — surprise, speech
    "jaw drop",           # index 11 — surprise, open mouth
]



# ── Colour configuration ────────────────────────────────────────────────────────

#: BGR colour map used to draw each label's trace line.
#: Within each group, hues are spread ~45° apart for maximum distinctiveness.
_LABEL_COLORS: Dict[str, tuple] = {
    # ── Head Gestures (5 active classes) ──────────────────────────────────────────
    "Nod":      (255, 230,  80),   # cyan-yellow
    "Shake":    ( 50,  50, 230),   # vivid red
    "Tilt":     ( 80, 240, 120),   # bright green
    "Turn":     ( 30, 160, 255),   # orange
    "Up_down":  (230,  80, 220),   # magenta-violet
    # ── Blink / Saccade ───────────────────────────────────────────────────────────
    "Blink":    (255, 215,  60),   # sky cyan
    "Saccade":  ( 60, 130, 255),   # amber-orange
    # ── Facial Expressions (8 classes) ────────────────────────────────────────────
    "Neutral":  (190, 190, 190),   # light grey
    "Happy":    (  0, 220, 255),   # golden yellow
    "Sad":      (215, 100,  55),   # steel blue
    "Anger":    ( 40,  40, 220),   # vivid red
    "Fear":     (210,  55, 160),   # purple
    "Disgust":  ( 55, 200,  55),   # mid green
    "Surprise": (255, 200,  30),   # bright teal
    "Other":    ( 30, 140, 255),   # vivid orange
    # ── Valence / Arousal ─────────────────────────────────────────────────────────
    "Valence":  (255, 190,  80),   # light cyan-blue
    "Arousal":  ( 80,  80, 220),   # coral-red
    # ── Action Units (6 selected) ─────────────────────────────────────────────────
    "inner brow raiser":  (180,  90, 255),   # violet
    "brow lowerer":       ( 50,  50, 230),   # vivid red
    "cheek raiser":       (  0, 220, 160),   # teal-green
    "lip corner puller": (  0, 220, 255),   # golden yellow
    "lips part":         (255, 180,  60),   # sky blue
    "jaw drop":          (180, 255, 100),   # lime-green
}

# ── Right-panel section layout ──────────────────────────────────────────────────

#: Ordered list of sections rendered in the right panel.
_PANEL_SECTIONS = [
    dict(
        title="Facial Expression",
        sources=[("expression", l) for l in _EXPRESSION_LABELS],
        skip=set(),
    ),
    dict(
        title="Action Units",
        sources=[("action_unit", l) for l in _AU_SELECTED],
        skip=set(),
    ),
    dict(
        title="Valence / Arousal",
        sources=[("valence_arousal", l) for l in _VA_LABELS],
        skip=set(),
    ),
    dict(
        title="Head Gesture",
        sources=[("head_gesture", l) for l in _HEAD_GESTURE_LABELS],
        skip={"None"},
    ),
    dict(
        title="Blink / Saccade",
        sources=[("blink", "Blink"), ("saccade", "Saccade")],
        skip=set(),
    ),
]

_SECTION_TITLE_COLOR = (43, 210, 255)   # BGR cyan-yellow
_RIGHT_BG            = (35, 3, 19)       # BGR near-black
_DIVIDER_COLOR       = (55, 55, 55)      # BGR dark grey
_DASH_LINE_COLOR     = (200, 200, 200)   # BGR light grey


# ── Task normalisation configuration ───────────────────────────────────────────

_TASK_CONFIGS = [
    dict(key="head_gesture",    labels=_HEAD_GESTURE_LABELS, mode="softmax", skip={"None"}),
    dict(key="expression",      labels=_EXPRESSION_LABELS,   mode="softmax", skip=set()),
    dict(key="blink",           labels=_BLINK_LABELS,        mode="softmax", skip=set()),
    dict(key="saccade",         labels=_SACCADE_LABELS,      mode="softmax", skip=set()),
    dict(key="valence_arousal", labels=_VA_LABELS,           mode="tanh",    skip=set()),
    # AUs are independent binary classifiers → sigmoid per channel, skip unselected.
    dict(key="action_unit",     labels=_AU_LABELS,           mode="sigmoid",
         skip=set(_AU_LABELS) - set(_AU_SELECTED)),
]


# ── Math helpers ───────────────────────────────────────────────────────────────

def _softmax(x: np.ndarray) -> np.ndarray:
    """Compute softmax probabilities over a 1-D array.

    Uses the max-subtraction trick for numerical stability.

    Parameters
    ----------
    x:
        Input logits of arbitrary shape (treated as a flat vector).

    Returns
    -------
    np.ndarray
        Softmax probabilities (same shape as *x*), summing to 1.
    """
    x = np.asarray(x, dtype=np.float32)
    e = np.exp(x - x.max())
    return e / (e.sum() + 1e-8)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Apply the sigmoid function element-wise.

    Parameters
    ----------
    x:
        Input array.

    Returns
    -------
    np.ndarray
        Values in the range ``(0, 1)``.
    """
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float32)))


# ── Data loading ───────────────────────────────────────────────────────────────

def _frame_idx_from_key(key: str) -> int:
    """Convert a ``'frame_XXXXXXXX'`` LMDB key to an integer frame index.

    Parameters
    ----------
    key:
        String of the form ``'frame_00000042'``.

    Returns
    -------
    int
        The numeric frame index (e.g. ``42``).
    """
    return int(key.rsplit("_", 1)[-1])


def _resize_bbox(bbox: np.ndarray, new_w: float, new_h: float) -> np.ndarray:
    """Resize a bounding box to a new width/height while keeping the centre.

    Parameters
    ----------
    bbox:
        ``[x1, y1, x2, y2]`` bounding box array.
    new_w:
        Desired width in pixels.
    new_h:
        Desired height in pixels.

    Returns
    -------
    np.ndarray
        ``[x1, y1, x2, y2]`` integer array centred on the original box.
    """
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return np.array(
        [int(cx - new_w / 2), int(cy - new_h / 2),
         int(cx + new_w / 2), int(cy + new_h / 2)],
        dtype=np.int32,
    )


def load_omnihead_lmdb(lmdb_path: str) -> Dict[int, dict]:
    """Load all OmniHead predictions from an LMDB file.

    Parameters
    ----------
    lmdb_path:
        Path to an ``omnihead_*.lmdb`` file produced by
        :func:`~omnihead.extraction_omnihead.extract_omnihead`.

    Returns
    -------
    dict
        ``{frame_idx (int): feature_dict}`` where *feature_dict* contains
        numpy arrays for each prediction key (``head_gesture``, ``gaze``,
        ``head_bbox``, …).
    """
    keys = FeatureExtractionManagerLMDB.read_keys(lmdb_path)
    env  = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False)
    data: Dict[int, dict] = {}
    try:
        with env.begin() as txn:
            for key in tqdm(keys, desc="Loading LMDB", leave=False):
                raw = txn.get(key.encode())
                if raw is None:
                    continue
                data[_frame_idx_from_key(key)] = _deserialize_dict(raw)
    finally:
        env.close()
    return data


def _get_max_head_bbox(
    predictions: Dict[int, dict],
    padding_ratio: float,
) -> Optional[np.ndarray]:
    """Compute a fixed crop region that encompasses all head bboxes in the video.

    Expands each per-frame bounding box by *padding_ratio*, then takes the
    union of all expanded boxes and returns a square crop centred on that union.
    Using a fixed crop across the whole clip keeps the head centred and avoids
    jitter between frames.

    Parameters
    ----------
    predictions:
        Per-frame prediction dict returned by :func:`load_omnihead_lmdb`.
    padding_ratio:
        Fractional padding added to the larger side of each bounding box before
        computing the union (e.g. ``0.3`` → 30 % padding).

    Returns
    -------
    np.ndarray or None
        ``[x1, y1, x2, y2]`` integer array for the square crop region, or
        ``None`` if no bounding boxes were found in *predictions*.
    """
    bboxes = []
    for feat in predictions.values():
        bbox = feat.get("head_bbox")
        if bbox is not None:
            bbox_arr = np.array(bbox[:4], dtype=np.float32)
            w = bbox_arr[2] - bbox_arr[0]
            h = bbox_arr[3] - bbox_arr[1]
            new_size = max(w, h) * (1 + padding_ratio)
            bboxes.append(_resize_bbox(bbox_arr, new_size, new_size))
    if not bboxes:
        return None
    bboxes_np = np.array(bboxes)
    x1 = int(np.min(bboxes_np[:, 0]))
    y1 = int(np.min(bboxes_np[:, 1]))
    x2 = int(np.max(bboxes_np[:, 2]))
    y2 = int(np.max(bboxes_np[:, 3]))
    side = max(x2 - x1, y2 - y1)
    return _resize_bbox(np.array([x1, y1, x2, y2]), side, side)


# ── Pre-normalised trace cache ──────────────────────────────────────────────────

def _build_traces(predictions: Dict[int, dict]) -> Dict[str, Dict[str, Dict[int, float]]]:
    """Pre-compute ``[0, 1]``-normalised probability arrays for every task label.

    Iterates over all frames once and normalises raw model logits using the
    mode specified per task (``softmax``, ``tanh``, or ``sigmoid``).  The
    resulting dict is used for O(1) frame lookups during rendering.

    Parameters
    ----------
    predictions:
        Per-frame prediction dict returned by :func:`load_omnihead_lmdb`.

    Returns
    -------
    dict
        ``{task_key: {label: {frame_idx: float}}}`` with values in ``[0, 1]``.
    """
    traces: Dict[str, Dict[str, Dict[int, float]]] = {}
    for cfg in _TASK_CONFIGS:
        k             = cfg["key"]
        active_labels = [l for l in cfg["labels"] if l not in cfg["skip"]]
        active_indices = [cfg["labels"].index(l) for l in active_labels]
        task_traces: Dict[str, Dict[int, float]] = {l: {} for l in active_labels}

        for fi, feat in predictions.items():
            raw = feat.get(k)
            if raw is None:
                continue
            raw = np.asarray(raw, dtype=np.float32).flatten()

            if cfg["mode"] == "softmax":
                probs = _softmax(raw)
            elif cfg["mode"] == "tanh":
                probs = np.tanh(raw) * 0.5 + 0.5
            elif cfg["mode"] == "sigmoid":
                probs = _sigmoid(raw)
            else:
                probs = raw

            for label, li in zip(active_labels, active_indices):
                task_traces[label][fi] = float(probs[li]) if li < len(probs) else 0.0

        traces[k] = task_traces
    return traces


# ── Drawing helpers ─────────────────────────────────────────────────────────────

def _draw_dashed_vline(
    canvas: np.ndarray,
    x: int,
    y_top: int,
    y_bot: int,
    color: tuple = (200, 200, 200),
    thickness: int = 1,
    n_intervals: int = 14,
) -> None:
    """Draw a vertical dashed line on *canvas* in-place.

    Parameters
    ----------
    canvas:
        BGR image to draw on.
    x:
        Horizontal pixel position for the line.
    y_top:
        Top pixel coordinate (inclusive).
    y_bot:
        Bottom pixel coordinate (inclusive).
    color:
        BGR colour tuple.
    thickness:
        Line thickness in pixels.
    n_intervals:
        Total number of equal-length segments; odd segments are drawn, even
        ones are left blank to create the dashed appearance.
    """
    seg = (y_bot - y_top) / n_intervals
    for i in range(0, n_intervals, 2):
        y0 = int(y_top + i * seg)
        y1 = int(y_top + (i + 1) * seg)
        cv2.line(canvas, (x, y0), (x, y1), color, thickness, cv2.LINE_AA)


def _crop_head_region(
    frame: np.ndarray,
    bbox: Optional[np.ndarray],
    max_bbox: Optional[np.ndarray],
    out_size: int,
) -> Tuple[np.ndarray, Optional[Tuple[int, int]], Optional[Tuple[int, int, int, int]]]:
    """Crop and resize the head region to a square of *out_size* × *out_size*.

    The crop window is defined by *max_bbox* (the per-video fixed crop region),
    ensuring a stable, jitter-free head crop across frames.  The per-frame
    *bbox* is used only to compute the face centre and its coordinates in the
    cropped space (for gaze arrow positioning).

    Parameters
    ----------
    frame:
        Full BGR video frame ``(H, W, 3) uint8``.
    bbox:
        Per-frame head bounding box ``[x1, y1, x2, y2]``, or ``None`` when no
        detection is available for the current frame.
    max_bbox:
        Fixed square crop region ``[x1, y1, x2, y2]`` (see
        :func:`_get_max_head_bbox`), or ``None``.
    out_size:
        Side length of the output square crop in pixels.

    Returns
    -------
    crop : np.ndarray
        ``(out_size, out_size, 3) uint8`` head crop, padded with black if the
        crop region falls partly outside the frame.
    face_center : tuple[int, int] or None
        ``(cx, cy)`` pixel coordinates of the face centre in the returned
        *crop*, or ``None`` when *bbox* is ``None``.
    bbox_in_crop : tuple[int, int, int, int] or None
        ``(x1, y1, x2, y2)`` bounding box coordinates mapped into the *crop*
        coordinate space, or ``None`` when *bbox* is ``None``.
    """
    if bbox is None or max_bbox is None:
        out = np.zeros((out_size, out_size, 3), dtype=np.uint8)
        cv2.putText(
            out, "No detection", (out_size // 6, out_size // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1, cv2.LINE_AA,
        )
        return out, None, None

    vh, vw = frame.shape[:2]
    x1, y1, x2, y2 = max_bbox[:4].astype(float)

    cx1 = max(0, int(x1))
    cy1 = max(0, int(y1))
    cx2 = min(vw, int(x2))
    cy2 = min(vh, int(y2))

    # Ensure the crop is square by taking the shorter side.
    min_side = min(cx2 - cx1, cy2 - cy1)
    cx1, cy1, cx2, cy2 = _resize_bbox(np.array([cx1, cy1, cx2, cy2]), min_side, min_side)

    crop = frame[cy1:cy2, cx1:cx2].copy()
    ch, cw = crop.shape[:2]
    if ch == 0 or cw == 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8), None, None

    scale   = out_size / max(ch, cw)
    new_w   = int(cw * scale)
    new_h   = int(ch * scale)
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    out   = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    x_off = (out_size - new_w) // 2
    y_off = (out_size - new_h) // 2
    out[y_off:y_off + new_h, x_off:x_off + new_w] = resized

    # Map per-frame bbox into the output crop coordinate space.
    bbox_x1 = int((bbox[0] - cx1) * scale + x_off)
    bbox_y1 = int((bbox[1] - cy1) * scale + y_off)
    bbox_x2 = int((bbox[2] - cx1) * scale + x_off)
    bbox_y2 = int((bbox[3] - cy1) * scale + y_off)

    face_cx = int((bbox_x1 + bbox_x2) / 2.0)
    face_cy = int((bbox_y1 + bbox_y2) / 2.0)

    return out, (face_cx, face_cy), (bbox_x1, bbox_y1, bbox_x2, bbox_y2)


def _draw_gaze(
    frame: np.ndarray,
    gaze: np.ndarray,
    cx: int,
    cy: int,
    ref_width: float,
    color: tuple = (255, 50, 255),
) -> None:
    """Draw a gaze direction arrow centred at ``(cx, cy)`` on *frame* in-place.

    The arrow length is proportional to *ref_width* (typically the head crop
    width), and a yellow halo circle marks the gaze radius.

    Parameters
    ----------
    frame:
        BGR image to draw on (modified in-place).
    gaze:
        3-D unit-sphere gaze vector ``[gx, gy, gz]`` in camera coordinates.
    cx, cy:
        Pixel coordinates of the arrow origin (face centre in the crop).
    ref_width:
        Reference size (pixels) used to scale the arrow length and thickness.
    color:
        BGR colour for the arrow shaft and tip.
    """
    g = np.asarray(gaze, dtype=np.float32)
    norm = np.linalg.norm(g)
    if norm < 1e-6:
        return
    g /= norm
    length    = max(10, int(ref_width * 0.50))
    thickness = max(2, int(ref_width * 0.020))
    dx = int(-length * g[0])
    dy = int(-length * g[1])
    cv2.circle(frame, (cx, cy), length + 1, (255, 255, 0),
               max(1, thickness // 2), cv2.LINE_AA)
    cv2.arrowedLine(frame, (cx, cy), (cx + dx, cy + dy),
                    color, max(1, int(thickness / 1.5)), cv2.LINE_AA, tipLength=0.18)


def _draw_gaze_sphere(
    canvas: np.ndarray,
    gaze: np.ndarray,
    x: int,
    y: int,
    size: int,
) -> None:
    """Draw a sphere gaze inset centred at ``(x, y)`` with radius *size* / 2.

    Renders a polar meridian arc, an azimuthal latitude arc, a line from the
    sphere centre to the gaze point, and a dot at the gaze point.  The sphere
    background is subtly darkened to read against any frame content.

    Parameters
    ----------
    canvas:
        BGR image to draw on (modified in-place).
    gaze:
        3-D unit-sphere gaze vector ``[gx, gy, gz]`` in camera coordinates.
    x, y:
        Pixel coordinates of the sphere centre.
    size:
        Diameter of the sphere in pixels.
    """
    r   = int(size * 0.5)
    y1  = max(0, y - int(size // 2))
    y2  = min(canvas.shape[0], y + int(size // 2))
    x1  = max(0, x - int(size // 2))
    x2  = min(canvas.shape[1], x + int(size // 2))

    cx = (x2 - x1) // 2
    cy = (y2 - y1) // 2

    sub   = canvas[y1:y2, x1:x2]
    layer = np.zeros_like(sub)

    c_outline     = (230, 230, 230)
    c_arc         = (190, 190, 190)
    c_arc_lighter = (230, 230, 230)
    c_dot         = (255, 255, 255)

    # Sphere outline.
    cv2.ellipse(layer, (cx, cy), (r, r), 0, 0, 360, c_outline, 2, cv2.LINE_AA)

    g = np.asarray(gaze, dtype=np.float32)
    # Convert from camera frame to drawing frame (flip x and z).
    g[0] = -g[0]
    g[2] = -g[2]
    norm = np.linalg.norm(g)

    if norm > 1e-6:
        g /= norm
        phi  = np.arctan2(g[0], g[2])                    # azimuth (xz plane)
        n    = 80
        ts   = np.linspace(-np.pi, np.pi, n)

        # Polar (meridian) arc at azimuth phi.
        mx = (cx + r * np.sin(ts) * np.sin(phi)).astype(np.int32)
        my = (cy - r * np.cos(ts)).astype(np.int32)
        cv2.polylines(layer, [np.stack([mx, my], axis=1)], False, c_arc, 1, cv2.LINE_AA)

        # Azimuthal (latitude) arc.
        rho = np.sqrt(g[1] ** 2 + g[2] ** 2)
        if rho > 1e-6:
            mx = (cx + r * np.cos(ts)).astype(np.int32)
            my = (cy - r * (g[1] / rho) * np.sin(ts)).astype(np.int32)
            cv2.polylines(layer, [np.stack([mx, my], axis=1)], False, c_arc, 1, cv2.LINE_AA)

        # Line from sphere centre to gaze point.
        gx_s = cx + int(r * g[0])
        gy_s = cy - int(r * g[1])
        cv2.line(layer, (cx, cy), (gx_s, gy_s), c_arc, 1, cv2.LINE_AA)
        cv2.line(layer, (cx, cy), (gx_s, gy_s), c_arc_lighter, 2, cv2.LINE_AA)

        # Gaze dot at the arc intersection.
        dot_r = max(1, size // 45)
        cv2.circle(layer, (gx_s, gy_s), dot_r, c_dot, -1, cv2.LINE_AA)

    # Subtle interior tint so the sphere reads against any background.
    fill_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.ellipse(fill_mask, (cx, cy), (r, r), 0, 0, 360, 255, -1)
    result  = sub.copy().astype(np.float32)
    m_int   = fill_mask.astype(bool)
    result[m_int] = result[m_int] * 0.82 + 12

    # Blend arcs / outline at ~78 % opacity.
    line_mask = layer.max(axis=2) > 0
    alpha     = 0.78
    result[line_mask] = (
        result[line_mask] * (1.0 - alpha)
        + layer[line_mask].astype(np.float32) * alpha
    )

    canvas[y1:y2, x1:x2] = np.clip(result, 0, 255).astype(np.uint8)


def _draw_gaze_inset(
    canvas: np.ndarray,
    gaze: np.ndarray,
    x: int,
    y: int,
    size: int,
) -> None:
    """Draw a bird's-eye-view gaze direction circle inset at ``(x, y)``.

    Renders a white filled circle with a yellow border and a pink arrow
    indicating the horizontal gaze direction.

    Parameters
    ----------
    canvas:
        BGR image to draw on (modified in-place).
    gaze:
        3-D unit-sphere gaze vector ``[gx, gy, gz]`` in camera coordinates.
    x, y:
        Top-left pixel coordinates of the inset bounding square.
    size:
        Side length of the inset in pixels (the circle fills the square).
    """
    radius = size // 2
    icx    = x + radius
    icy    = y + radius

    cv2.circle(canvas, (icx, icy), radius, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (icx, icy), radius, (255, 255, 0), 3, cv2.LINE_AA)

    g = np.asarray(gaze, dtype=np.float32)
    norm = np.linalg.norm(g)
    if norm < 1e-6:
        return
    g /= norm

    arrow_len = int(radius * 0.75)
    dx = int(-arrow_len * g[0])   # left / right
    dz = int(-arrow_len * g[2])   # forward / back → vertical in top-down view

    end_x = min(x + size, max(x, icx + dx))
    end_y = min(y + size, max(y, icy + dz))

    thickness = max(2, size // 20)
    cv2.arrowedLine(canvas, (icx, icy), (end_x, end_y),
                    (255, 50, 255), thickness, cv2.LINE_AA, tipLength=0.28)


def _draw_frame_number(frame: np.ndarray, frame_idx: int) -> None:
    """Overlay a frame-number badge in the top-right corner of *frame* in-place.

    The badge has a black background and white text.  Font scale is adaptive to
    the frame height so it remains readable at any resolution.

    Parameters
    ----------
    frame:
        BGR image to draw on (modified in-place).
    frame_idx:
        Frame number to display (e.g. ``42`` renders as ``#42``).
    """
    h, w = frame.shape[:2]
    label = f"#{frame_idx}"
    scale = max(0.4, h / 1200)
    thick = max(1, int(2 * scale))
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(frame, (w - tw - 12, 4), (w - 4, th + 14), (0, 0, 0), -1)
    cv2.putText(frame, label, (w - tw - 8, th + 10),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)


def _draw_right_panel(
    canvas: np.ndarray,
    traces: Dict[str, Dict[str, Dict[int, float]]],
    current_frame_idx: int,
    x_offset: int,
    window: int,
    panel_width: int,
    panel_height: int,
) -> None:
    """Render the scrolling trace panel on the right side of *canvas* in-place.

    Draws a section for each entry in :data:`_PANEL_SECTIONS`.  Each section
    contains a title, a scrolling polyline trace per label, and a legend on the
    right margin.  A dashed vertical line marks the current frame position.

    Parameters
    ----------
    canvas:
        BGR output frame to draw on (modified in-place).
    traces:
        Pre-computed trace dict returned by :func:`_build_traces`.
    current_frame_idx:
        Index of the frame being rendered (used to centre the scrolling window).
    x_offset:
        Horizontal pixel offset where the right panel starts.
    window:
        Number of frames visible in the scrolling window.
    panel_width:
        Width of the right panel in pixels.
    panel_height:
        Height of the right panel in pixels (equals the total canvas height).
    """
    canvas[:, x_offset:] = _RIGHT_BG

    n_rows       = len(_PANEL_SECTIONS)
    row_h        = panel_height // n_rows
    left_margin  = 8
    right_margin = 120
    trace_w      = panel_width - left_margin - right_margin
    half_w       = window // 2
    title_h      = max(16, int(row_h * 0.22))

    for row_i, section in enumerate(_PANEL_SECTIONS):
        y_top = row_i * row_h
        y_bot = y_top + row_h

        if row_i > 0:
            cv2.line(canvas, (x_offset, y_top), (x_offset + panel_width, y_top),
                     _DIVIDER_COLOR, 1)

        title_scale = max(0.35, panel_height / 1000)
        cv2.putText(
            canvas, section["title"],
            (x_offset + left_margin, y_top + title_h - 6),
            cv2.FONT_HERSHEY_SIMPLEX, title_scale,
            _SECTION_TITLE_COLOR, 1, cv2.LINE_AA,
        )

        # Draw legend labels.
        label_h = y_top + title_h
        for _, label in section["sources"]:
            if label in section["skip"]:
                continue
            color = _LABEL_COLORS.get(label, (180, 180, 180))
            cv2.putText(
                canvas, label[:12],
                (x_offset + panel_width - right_margin + 4, label_h),
                cv2.FONT_HERSHEY_SIMPLEX, title_scale * 0.8, color, 1, cv2.LINE_AA,
            )
            label_h += int(row_h * 0.113)

        trace_x0 = x_offset + left_margin
        trace_x1 = x_offset + left_margin + trace_w
        trace_y0 = y_top + title_h
        trace_h  = y_bot - trace_y0

        # Dashed centre-line marks the current frame.
        x_center = trace_x0 + trace_w // 2
        _draw_dashed_vline(canvas, x_center, y_top, y_bot, _DASH_LINE_COLOR, 1)

        label_ys = []
        for task_key, label in section["sources"]:
            if label in section["skip"]:
                continue
            val_map = traces.get(task_key, {}).get(label, {})
            color   = _LABEL_COLORS.get(label, (180, 180, 180))

            xs = np.arange(current_frame_idx - half_w, current_frame_idx + half_w + 1)
            ys = np.array([val_map.get(int(fi), 0.0) for fi in xs], dtype=np.float32)
            ys = np.clip(ys, 0.0, 1.0)

            # value=0 → bottom (y_bot-2), value=1 → top of trace area (trace_y0+2).
            px = np.linspace(trace_x0, trace_x1 - 1, len(xs)).astype(np.int32)
            py = (trace_y0 + trace_h - 2 - ys * (trace_h - 4)).astype(np.int32)
            py = np.clip(py, trace_y0, y_bot - 1)

            pts = np.stack([px, py], axis=1)
            cv2.polylines(canvas, [pts], False, color, 1, cv2.LINE_AA)

            label_ys.append((int(py[-1]), label, color))

        # Nudge overlapping label positions downward.
        label_ys.sort(key=lambda t: t[0])
        prev_y = -999
        for ly, label, color in label_ys:
            ly = max(trace_y0 + 8, min(y_bot - 4, ly))
            if ly - prev_y < 9:
                ly = min(y_bot - 4, prev_y + 9)
            prev_y = ly


# ── Public API ──────────────────────────────────────────────────────────────────

def draw_omnihead(
    clip_path: str,
    lmdb_path: str,
    output_path: str,
    fps: Optional[float] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    trace_window: int = 120,
    out_height: int = 720,
    padding_ratio: float = 0.3,
    draw_gaze_sphere: bool = False,
) -> None:
    """Render OmniHead predictions as a side-by-side head crop + trace panel.

    Reads predictions from *lmdb_path*, computes a fixed crop window that
    covers all detected head positions, and writes a two-panel annotated video:

    * **Left panel** — head crop with a gaze arrow (or sphere inset) and a
      frame-number badge.
    * **Right panel** — scrolling probability traces for facial expression,
      valence/arousal, head gesture, and blink/saccade.

    The output is re-muxed to H.264 for broad player compatibility.

    Parameters
    ----------
    clip_path:
        Path to the source video file.
    lmdb_path:
        Path to an ``omnihead_*.lmdb`` produced by
        :func:`~omnihead.extraction_omnihead.extract_omnihead`.
    output_path:
        Destination path for the annotated MP4 (parent directory is created
        if absent).
    fps:
        Output frame rate.  When ``None`` the source video's FPS is used.
    start_frame:
        First frame to render, **1-indexed**.  Defaults to the first key in
        *lmdb_path*.
    end_frame:
        Last frame to render, **1-indexed inclusive**.  Defaults to the last
        key in *lmdb_path*.
    trace_window:
        Number of frames visible in the scrolling trace panel.
    out_height:
        Output frame height in pixels; the left panel is a square of
        ``out_height × out_height`` and the right panel has the same height.
    padding_ratio:
        Fractional padding added around the head bounding box when computing
        the fixed crop region (e.g. ``0.3`` → 30 % padding per side).
    draw_gaze_sphere:
        If ``True``, render a 3-D sphere gaze inset in the top-left corner
        instead of the default bird's-eye arrow inset.

    Raises
    ------
    IOError
        If the source video cannot be opened.
    ValueError
        If *start_frame* is greater than *end_frame*.
    """
    logger.info("Loading OmniHead predictions from '%s' …", lmdb_path)
    predictions = load_omnihead_lmdb(lmdb_path)
    if not predictions:
        logger.error("LMDB '%s' is empty — nothing to render.", lmdb_path)
        return

    max_head_bbox = _get_max_head_bbox(predictions, padding_ratio)
    traces = _build_traces(predictions)

    if start_frame is None:
        start_frame = min(predictions.keys())
    if end_frame is None:
        end_frame = max(predictions.keys())
    start_frame = max(1, start_frame)

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: '{clip_path}'")

    src_fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_fps    = fps if fps is not None else src_fps
    tot_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_frame  = min(tot_frames, end_frame)

    if start_frame > end_frame:
        cap.release()
        raise ValueError(f"start_frame ({start_frame}) > end_frame ({end_frame})")

    left_w   = out_height
    right_w  = out_height
    out_w    = left_w + right_w
    inset_sz = out_height // 5

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, out_fps, (out_w, out_height))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)
    n_frames = end_frame - start_frame + 1
    logger.info("Rendering frames %d–%d …", start_frame, end_frame)

    for frame_idx in tqdm(range(start_frame, end_frame + 1), total=n_frames, desc="Rendering"):
        ok, frame = cap.read()
        if not ok:
            logger.warning("Could not read frame %d — stopping early.", frame_idx)
            break

        feat = predictions.get(frame_idx, {})

        # Parse per-frame bounding box.
        bbox = None
        raw_bbox = feat.get("head_bbox")
        if raw_bbox is not None:
            raw_bbox = np.asarray(raw_bbox, dtype=np.float32).flatten()
            if len(raw_bbox) >= 4 and not np.all(raw_bbox == 0):
                bbox = raw_bbox[:4]

        # Parse gaze vector.
        gaze = None
        raw_gaze = feat.get("gaze")
        if raw_gaze is not None:
            raw_gaze = np.asarray(raw_gaze, dtype=np.float32).flatten()
            if len(raw_gaze) >= 3 and np.linalg.norm(raw_gaze) > 1e-6:
                gaze = raw_gaze[:3]

        canvas = np.zeros((out_height, out_w, 3), dtype=np.uint8)

        # Left panel: head crop.
        crop, face_center, bbox_in_head_crop = _crop_head_region(
            frame, bbox, max_head_bbox, out_height,
        )

        if gaze is not None and face_center is not None and bbox_in_head_crop is not None:
            bw = float(bbox_in_head_crop[2] - bbox_in_head_crop[0])
            bh = float(bbox_in_head_crop[3] - bbox_in_head_crop[1])
            head_size = bw + 0.1 * max(bw, bh)
            if draw_gaze_sphere:
                _draw_gaze_sphere(canvas, gaze, x=10, y=10, size=int(head_size))
            else:
                _draw_gaze(crop, gaze, face_center[0], face_center[1], head_size)

        canvas[:, :left_w] = crop
        _draw_frame_number(canvas[:, :left_w], frame_idx)

        # Top-left inset: gaze direction indicator.
        if gaze is not None and not draw_gaze_sphere:
            _draw_gaze_inset(canvas, gaze, x=10, y=10, size=inset_sz)
        else:
            # Placeholder circle when gaze is unavailable or sphere is active.
            icx = 10 + inset_sz // 2
            icy = 10 + inset_sz // 2
            cv2.circle(canvas, (icx, icy), inset_sz // 2, (70, 70, 70), 2, cv2.LINE_AA)

        # Right panel: scrolling traces.
        _draw_right_panel(
            canvas, traces, frame_idx,
            x_offset=left_w,
            window=trace_window,
            panel_width=right_w,
            panel_height=out_height,
        )

        writer.write(canvas)

    cap.release()
    writer.release()

    # Re-mux to H.264 for broad player compatibility.
    h264_path = output_path.replace(".mp4", "_h264.mp4")
    remux_to_h264(output_path, h264_path)
    os.remove(output_path)
    os.rename(h264_path, output_path)

    logger.info("Saved annotated video (%d frames) → %s", n_frames, output_path)


# ── CLI ─────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Command-line entry point for OmniHead visualisation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Visualize OmniHead extraction results on a video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--clip_path",       required=True,
                        help="Path to the source video.")
    parser.add_argument("--lmdb_path",       required=True,
                        help="Path to omnihead_*.lmdb produced by extraction_omnihead.")
    parser.add_argument("--output_path",     required=True,
                        help="Output MP4 path (e.g. output/annotated.mp4).")
    parser.add_argument("--fps",             type=float, default=None,
                        help="Output FPS (defaults to source video FPS).")
    parser.add_argument("--start_frame",     type=int,   default=None,
                        help="First frame to render, 1-indexed (default: first LMDB key).")
    parser.add_argument("--end_frame",       type=int,   default=None,
                        help="Last frame to render, 1-indexed inclusive (default: last LMDB key).")
    parser.add_argument("--trace_window",    type=int,   default=120,
                        help="Number of frames visible in the scrolling trace panel.")
    parser.add_argument("--out_height",      type=int,   default=720,
                        help="Output height in pixels (left panel is square: out_height × out_height).")
    parser.add_argument("--padding_ratio",   type=float, default=0.3,
                        help="Fractional padding added around head bbox for the crop.")
    parser.add_argument("--draw_gaze_sphere", action="store_true",
                        help="Render a 3-D sphere gaze inset instead of the bird's-eye circle.")
    args = parser.parse_args()

    draw_omnihead(
        clip_path        = args.clip_path,
        lmdb_path        = args.lmdb_path,
        output_path      = args.output_path,
        fps              = args.fps,
        start_frame      = args.start_frame,
        end_frame        = args.end_frame,
        trace_window     = args.trace_window,
        out_height       = args.out_height,
        padding_ratio    = args.padding_ratio,
        draw_gaze_sphere = args.draw_gaze_sphere,
    )


if __name__ == "__main__":
    main()
