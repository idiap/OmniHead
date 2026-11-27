# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Head-track visualization utilities.

Renders YOLO+BotSort head-track bounding boxes produced by
:mod:`omnihead.extraction_head_tracks` onto the original video and writes the
annotated result as an H.264 MP4.

Public API
----------
* :func:`draw_head_tracks` — main entry point; reads detections from LMDB,
  overlays bounding boxes on every frame, and writes the output video.
* :func:`draw_tracks_on_frame` — stateless per-frame drawing helper; useful
  when integrating into a custom rendering loop.
* :func:`load_detections_from_lmdb` — loads the full detection LMDB into a
  Python dict for random-access frame lookups.
"""

import argparse
import logging
import os
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

from omnihead.extraction.extraction_manager_lmdb import FeatureExtractionManagerLMDB
from omnihead.video_reader import remux_to_h264

logger = logging.getLogger(__name__)

# ── Colour palette ─────────────────────────────────────────────────────────────

#: RGB colour palette for track IDs.  Cycles automatically for IDs beyond 12.
_PALETTE = [
    (0,   200, 255),   # cyan-ish
    (255, 100,   0),   # orange
    (50,  220,  50),   # green
    (220,  50, 220),   # magenta
    (255, 220,   0),   # yellow
    (100, 100, 255),   # blue-violet
    (0,   200, 150),   # teal
    (255,  60,  60),   # red
    (160, 255,  80),   # lime
    (200,   0, 255),   # purple
    (0,   180, 255),   # sky
    (255, 160,   0),   # amber
]


def _track_color(head_id: int) -> tuple:
    """Return a stable BGR colour for the given track ID.

    Parameters
    ----------
    head_id:
        Integer track identifier.  The colour cycles through :data:`_PALETTE`
        using ``head_id % len(_PALETTE)``.

    Returns
    -------
    tuple
        ``(B, G, R)`` colour tuple suitable for OpenCV drawing functions.
    """
    c = _PALETTE[int(head_id) % len(_PALETTE)]
    return (c[2], c[1], c[0])   # RGB → BGR for OpenCV


# ── Low-level drawing helpers ──────────────────────────────────────────────────

def _draw_bbox_track(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple,
    thickness: int = 2,
    alpha: float = 0.15,
) -> None:
    """Draw a bounding box with a semi-transparent filled overlay.

    The fill is blended at *alpha* opacity over the original frame content,
    then a solid border is drawn on top.  The operation is **in-place**.

    Parameters
    ----------
    frame:
        BGR image ``(H, W, 3) uint8`` to draw on.
    x1, y1:
        Top-left corner of the box (pixel coordinates).
    x2, y2:
        Bottom-right corner of the box (pixel coordinates).
    color:
        BGR colour tuple for both the border and the fill tint.
    thickness:
        Border line thickness in pixels.
    alpha:
        Opacity of the filled overlay (0 = fully transparent, 1 = opaque).
    """
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)


def _draw_label_badge(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
    color: tuple,
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Draw a filled badge above the bounding box containing *label*.

    The badge is positioned directly above ``(x1, y1)``.  If it would extend
    above the top of the frame it is moved below ``(x1, y2)`` instead.  Text
    colour is automatically chosen (black or white) based on the badge
    background luminance.  The operation is **in-place**.

    Parameters
    ----------
    frame:
        BGR image ``(H, W, 3) uint8`` to draw on.
    x1, y1:
        Top-left corner of the associated bounding box.
    x2, y2:
        Bottom-right corner of the associated bounding box (used only for
        badge fall-back positioning when the top of the frame is reached).
    label:
        Text string to display inside the badge.
    color:
        BGR background colour for the badge rectangle.
    font_scale:
        OpenCV font scale factor.
    thickness:
        Text stroke thickness.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    pad_x, pad_y = 6, 4
    bx1 = x1
    bx2 = x1 + tw + 2 * pad_x
    by2 = y1
    by1 = y1 - th - 2 * pad_y - baseline

    # Keep badge inside the frame — fall back to below the box.
    if by1 < 0:
        by1, by2 = y2, y2 + th + 2 * pad_y + baseline

    cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, -1, cv2.LINE_AA)

    # Select white or dark text based on background luminance.
    r, g, b = color[2], color[1], color[0]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    text_color = (0, 0, 0) if lum > 140 else (255, 255, 255)

    cv2.putText(
        frame, label,
        (bx1 + pad_x, by2 - pad_y - baseline),
        font, font_scale, text_color, thickness, cv2.LINE_AA,
    )


def draw_tracks_on_frame(
    frame: np.ndarray,
    head_ids: np.ndarray,
    head_bboxes: np.ndarray,
    show_conf: bool = False,
    min_size: int = 8,
) -> np.ndarray:
    """Draw head-track annotations on a single video frame.

    Iterates over every ``(head_id, bbox)`` pair and draws a colour-coded
    bounding box plus a label badge.  Frames with the sentinel value ``-999``
    (no detection) are returned unchanged.  The operation is **in-place** on
    *frame* but the modified array is also returned for chaining.

    Parameters
    ----------
    frame:
        BGR image ``(H, W, 3) uint8``.  Modified in-place.
    head_ids:
        ``(N,)`` integer array of track IDs.  The sentinel ``-999`` indicates
        no detection and causes the frame to be returned as-is.
    head_bboxes:
        ``(N, 5)`` float array in ``[x1, y1, x2, y2, conf]`` format, or a
        scalar/1-D ``[-999]`` sentinel when there are no detections.
    show_conf:
        If ``True``, append the detection confidence score to the track label.
    min_size:
        Minimum box side length in pixels; boxes smaller than this in either
        dimension are silently skipped.

    Returns
    -------
    np.ndarray
        The annotated frame (same array, modified in-place).
    """
    if head_ids.ndim == 0 or (head_ids.size == 1 and head_ids.flat[0] == -999):
        return frame

    h_img, w_img = frame.shape[:2]
    scale = max(h_img, w_img) / 1080.0
    thickness = max(1, int(2 * scale))
    font_scale = max(0.35, 0.55 * scale)

    for head_id, bbox in zip(head_ids.tolist(), head_bboxes.tolist()):
        if int(head_id) == -999:
            continue

        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        conf = float(bbox[4]) if len(bbox) > 4 else None

        # Clip to frame boundaries.
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)

        if (x2 - x1) < min_size or (y2 - y1) < min_size:
            continue

        color = _track_color(int(head_id))

        label = f"Head {int(head_id):02d}"
        if show_conf and conf is not None:
            label += f"  {conf:.2f}"

        _draw_bbox_track(frame, x1, y1, x2, y2, color, thickness=thickness)
        _draw_label_badge(
            frame, x1, y1, x2, y2, label, color,
            font_scale=font_scale, thickness=max(1, thickness - 1),
        )

    return frame


# ── Frame-level data loader ────────────────────────────────────────────────────

def load_detections_from_lmdb(lmdb_path: str) -> dict:
    """Load all per-frame head detections from a ``head_detections.lmdb`` file.

    Parameters
    ----------
    lmdb_path:
        Path to the LMDB file produced by
        :func:`~omnihead.extraction_head_tracks.detect_heads_from_video`.

    Returns
    -------
    dict
        ``{frame_key (str): {"head_id": np.ndarray, "head_bbox": np.ndarray}}``
        for every frame stored in the database.
    """
    keys = FeatureExtractionManagerLMDB.read_keys(lmdb_path)
    env = FeatureExtractionManagerLMDB.get_env(lmdb_path)
    detections: dict = {}
    try:
        for key in tqdm(keys, desc="Loading detections"):
            data = FeatureExtractionManagerLMDB.read_features_from_env(env, key)
            detections[key] = data
    finally:
        env.close()
    return detections


# ── Public API ─────────────────────────────────────────────────────────────────

def draw_head_tracks(
    clip_path: str,
    lmdb_path: str,
    output_path: str,
    show_conf: bool = False,
    fps: Optional[float] = None,
    start_frame: int = 1,
    end_frame: Optional[int] = None,
) -> None:
    """Render head-track bounding boxes onto a video and write the result.

    Reads detections from *lmdb_path*, overlays coloured bounding boxes and
    track-ID badges on each frame of *clip_path*, and writes the annotated
    video to *output_path*.  The output is re-muxed to H.264 for broad
    compatibility.

    Parameters
    ----------
    clip_path:
        Path to the source video file.
    lmdb_path:
        Path to ``head_detections.lmdb`` produced by
        :func:`~omnihead.extraction_head_tracks.extract_head_tracks`.
    output_path:
        Destination path for the annotated MP4 (parent directory is created
        if absent).
    show_conf:
        If ``True``, append the detection confidence score to each label badge.
    fps:
        Output frame rate.  When ``None`` the source video's FPS is used.
    start_frame:
        First frame to render, **1-indexed** (default: ``1``).
    end_frame:
        Last frame to render, **1-indexed inclusive**.  When ``None`` the last
        frame of the video is used.

    Raises
    ------
    ValueError
        If *start_frame* is greater than the resolved *end_frame*.
    """
    detections = load_detections_from_lmdb(lmdb_path)

    cap = cv2.VideoCapture(clip_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_fps = fps if fps is not None else src_fps
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = max(1, start_frame)
    end_frame = min(total_frames, end_frame) if end_frame is not None else total_frames

    if start_frame > end_frame:
        cap.release()
        raise ValueError(f"start_frame ({start_frame}) must be <= end_frame ({end_frame})")

    # Seek directly to start_frame (0-indexed for OpenCV).
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)

    # Read one frame to get dimensions for VideoWriter.
    success, probe = cap.read()
    if not success:
        logger.warning("Could not read any frame from '%s'.", clip_path)
        cap.release()
        return
    h, w = probe.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, out_fps, (w, h))

    n_frames = end_frame - start_frame + 1
    for frame_idx in tqdm(range(start_frame, end_frame + 1), desc="Rendering", total=n_frames):
        success, frame = cap.read()
        if not success:
            logger.warning("Could not read frame %d — stopping early.", frame_idx)
            break

        key = f"frame_{frame_idx:08d}"
        if key in detections:
            d = detections[key]
            head_ids = d.get("head_id", np.array([-999]))
            head_bboxes = d.get("head_bbox", np.array([-999]))
            frame = draw_tracks_on_frame(frame, head_ids, head_bboxes, show_conf=show_conf)

        writer.write(frame)

    cap.release()
    writer.release()

    # Re-mux to H.264 for broad player compatibility.
    h264_path = output_path.replace(".mp4", "_h264.mp4")
    remux_to_h264(output_path, h264_path)
    os.remove(output_path)
    os.rename(h264_path, output_path)

    logger.info("Saved annotated video (%d frames) → %s", n_frames, output_path)


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Command-line entry point for head-track visualisation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Draw head-track bounding boxes on a video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--clip_path", required=True,
                        help="Path to source video.")
    parser.add_argument("--lmdb_path", required=True,
                        help="Path to head_detections.lmdb (output of extraction_head_tracks).")
    parser.add_argument("--output_path", required=True,
                        help="Output video path (e.g. output/annotated.mp4).")
    parser.add_argument("--show_conf", action="store_true",
                        help="Show detection confidence in the label.")
    parser.add_argument("--fps", type=float, default=None,
                        help="Output FPS (defaults to source video FPS).")
    parser.add_argument("--start_frame", type=int, default=1,
                        help="First frame to render, 1-indexed.")
    parser.add_argument("--end_frame", type=int, default=None,
                        help="Last frame to render, 1-indexed inclusive (default: last frame).")
    args = parser.parse_args()

    draw_head_tracks(
        clip_path=args.clip_path,
        lmdb_path=args.lmdb_path,
        output_path=args.output_path,
        show_conf=args.show_conf,
        fps=args.fps,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
    )


if __name__ == "__main__":
    main()
