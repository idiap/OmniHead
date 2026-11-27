# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Head detection and tracking pipeline for OmniHead.

This module implements the first stage of the OmniHead pipeline:

1. **Detection** — a custom YOLO model tracks heads frame-by-frame using the
   BotSort tracker, saving raw detections (head IDs + bounding boxes) to LMDB.
2. **Track assembly** — raw detections are aggregated into per-identity tracks,
   with optional interpolation of missing frames and moving-average smoothing.
3. **Persistence** — each track is saved as a ``.npy`` dict mapping
   ``"frame_XXXXXXXX"`` keys to ``{head_bbox_xyxy, head_conf}`` dicts.

Entry point
-----------
``extract_head_tracks(clip_path, output_dir, ...)``
    Run the full pipeline for a single video clip.

Output layout::

    {output_dir}/
    └── {video_name}/
        ├── head_detections.lmdb          # raw per-frame detections
        └── tracks/
            ├── track_head_0001_start_<frame>_end_<frame>.npy
            └── ...
"""

import argparse
import gc
import logging
import os
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from dotenv import load_dotenv
from tqdm import tqdm
from ultralytics import YOLO

from omnihead.extraction.extraction_manager_lmdb import FeatureExtractionManagerLMDB

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment / paths
# ---------------------------------------------------------------------------

load_dotenv()

_CHECKPOINTS_DIR = os.getenv("CHECKPOINTS_DIR")
_TRACKER_CONFIG_PATH = (
    os.path.join(_CHECKPOINTS_DIR, "models_head_tracks/config/botsort_custom.yaml")
    if _CHECKPOINTS_DIR
    else None
)


# ---------------------------------------------------------------------------
# Track helpers
# ---------------------------------------------------------------------------

def check_continuous_track(track_keys: List[str]) -> bool:
    """Return ``True`` if the frame keys form a gapless sequence.

    Parameters
    ----------
    track_keys:
        List of ``"frame_XXXXXXXX"`` strings belonging to one track.
    """
    frame_numbers = [int(k.replace("frame_", "")) for k in track_keys]
    return max(frame_numbers) - min(frame_numbers) + 1 == len(frame_numbers)


def interpolate_track(track: Dict[str, dict]) -> Dict[str, dict]:
    """Fill gaps in a track by linearly interpolating bounding boxes.

    Missing frames between the first and last observed frame are inserted with
    bounding boxes averaged from the nearest preceding and following detections.

    Parameters
    ----------
    track:
        ``{frame_key: {head_bbox_xyxy: list, head_conf: float}}``

    Returns
    -------
    dict
        The same track with missing frames inserted (sorted keys preserved).
    """
    track_keys = sorted(track.keys())
    if check_continuous_track(track_keys):
        return track

    frame_numbers = sorted(int(k.replace("frame_", "")) for k in track_keys)
    all_frames = set(range(min(frame_numbers), max(frame_numbers) + 1))
    missing_frames = sorted(all_frames - set(frame_numbers))

    for missing in missing_frames:
        prev = max((f for f in frame_numbers if f < missing), default=None)
        next_ = min((f for f in frame_numbers if f > missing), default=None)
        if prev is not None and next_ is not None:
            prev_key = f"frame_{prev:08d}"
            next_key = f"frame_{next_:08d}"
            prev_bbox = np.array(track[prev_key]["head_bbox_xyxy"])
            next_bbox = np.array(track[next_key]["head_bbox_xyxy"])
            interp_bbox = ((prev_bbox + next_bbox) / 2).tolist()
            track[f"frame_{missing:08d}"] = {
                "head_bbox_xyxy": interp_bbox,
                "head_conf": 0.0,
            }
            frame_numbers.append(missing)
            frame_numbers.sort()

    return track


def smooth_track(track: Dict[str, dict], window_size: int = 8) -> Dict[str, dict]:
    """Smooth bounding boxes in a track using a centred moving average.

    Parameters
    ----------
    track:
        ``{frame_key: {head_bbox_xyxy: list, head_conf: float}}``
    window_size:
        Number of frames in the smoothing window (must be odd for symmetric
        averaging; even values result in a slightly asymmetric window).

    Returns
    -------
    dict
        Track with smoothed bounding boxes.
    """
    track_keys = sorted(track.keys())
    bboxes = np.array([track[k]["head_bbox_xyxy"] for k in track_keys])
    smoothed = np.copy(bboxes)

    half = window_size // 2
    for i in range(len(bboxes)):
        start = max(0, i - half)
        end = min(len(bboxes), i + half + 1)
        smoothed[i] = bboxes[start:end].mean(axis=0)

    for key, bbox in zip(track_keys, smoothed):
        track[key]["head_bbox_xyxy"] = bbox.tolist()

    return track

def is_track_size_valide(track: Dict[str, dict], min_size: int) -> bool:
    """Filter out detections in a track that are smaller than a specified size.

    Parameters
    ----------
    track:
        ``{frame_key: {head_bbox_xyxy: list, head_conf: float}}``
    min_size:
        Minimum size (in pixels) for the width and height of the head bounding box.
    Returns
    -------
    bool
        True if the track is valid (i.e., all detections are above the minimum size), False otherwise.
    """
    track_keys = sorted(track.keys())
    bboxes = np.array([track[k]["head_bbox_xyxy"] for k in track_keys])
    bbox_width_average = np.mean(bboxes[:, 2] - bboxes[:, 0])

    if bbox_width_average < min_size:
        return False
    return True

def generate_tracks(
    head_detection_path: str,
    interpolate: bool = True,
    smooth: bool = True,
    smooth_window_size: int = 7,
    filter_head_size : int = 80
) -> Dict[int, Dict[str, dict]]:
    """Assemble per-identity tracks from raw LMDB detections.

    Reads all frame entries from the detection LMDB, groups bounding boxes by
    track ID, then optionally fills gaps and smooths trajectories.

    Parameters
    ----------
    head_detection_path:
        Path to ``head_detections.lmdb``.
    interpolate:
        If ``True``, fill missing frames by linear interpolation.
    smooth:
        If ``True``, apply a moving-average filter to bounding boxes.
    smooth_window_size:
        Number of frames in the smoothing window (must be odd for symmetric
        averaging; even values result in a slightly asymmetric window).
    filter_head_size:
        If set, filter out tracks whose average bounding box width 
        is smaller than this threshold (in pixels). else None

    Returns
    -------
    dict
        ``{track_id: {frame_key: {head_bbox_xyxy, head_conf}}}``
    """
    tracks: Dict[int, Dict[str, dict]] = {}
    keys = FeatureExtractionManagerLMDB.read_keys(head_detection_path)
    env = FeatureExtractionManagerLMDB.get_env(head_detection_path)

    try:
        for key in tqdm(keys, desc="Assembling tracks from detections"):
            data = FeatureExtractionManagerLMDB.read_features_from_env(env, key)
            head_ids = data.get("head_id", np.array([-999]))
            head_bboxes = data.get("head_bbox", np.array([-999]))

            for head_id, head_bbox in zip(head_ids.tolist(), head_bboxes.tolist()):
                if int(head_id) == -999:
                    continue
                tracks.setdefault(int(head_id), {})[key] = {
                    "head_bbox_xyxy": list(head_bbox[:4]),
                    "head_conf": float(head_bbox[4]) if len(head_bbox) > 4 else 0.0,
                }
    finally:
        env.close()

    head_ids = list(tracks.keys())
    for head_id in head_ids:
        if filter_head_size is not None:
            is_valid = is_track_size_valide(tracks[head_id], filter_head_size)
            if not is_valid:
                del tracks[head_id]
                continue

        if interpolate:
            tracks[head_id] = interpolate_track(tracks[head_id])
        if smooth:
            tracks[head_id] = smooth_track(tracks[head_id], window_size=smooth_window_size)

    return tracks


def save_tracks(tracks: Dict[int, Dict[str, dict]], output_path: str) -> None:
    """Save assembled tracks to individual ``.npy`` files.

    Each track is saved as a pickled dict with the filename convention::

        track_head_{id:04d}_{start_frame}_{end_frame}.npy

    The sentinel track ID ``-999`` (no-detection placeholder) is skipped.

    Parameters
    ----------
    tracks:
        Output of :func:`generate_tracks`.
    output_path:
        Directory where track files are written (created if absent).
    """
    os.makedirs(output_path, exist_ok=True)
    saved = 0
    for head_id, track in tracks.items():
        if head_id == -999:
            continue
        track_keys = sorted(track.keys())
        start = track_keys[0].replace("frame_", "start_")
        end = track_keys[-1].replace("frame_", "end_")
        file_path = os.path.join(output_path, f"track_head_{head_id:04d}_{start}_{end}")
        np.save(file_path, track, allow_pickle=True)
        saved += 1

    logger.info("Saved %d track(s) to '%s'.", saved, output_path)


# ---------------------------------------------------------------------------
# Detection pipeline
# ---------------------------------------------------------------------------

def load_model() -> YOLO:
    """Load the custom YOLO head-detection model from ``CHECKPOINTS_DIR``.

    Returns
    -------
    YOLO
        Loaded YOLO model (TorchScript format).

    Raises
    ------
    EnvironmentError
        If the ``CHECKPOINTS_DIR`` environment variable is not set.
    FileNotFoundError
        If the model checkpoint does not exist at the expected path.
    """
    if not _CHECKPOINTS_DIR:
        raise EnvironmentError(
            "CHECKPOINTS_DIR environment variable is not set. "
            "Create a .env file or export it before running."
        )
    model_ckpt = os.path.join(_CHECKPOINTS_DIR, "models_head_tracks/yolo11m_merged.torchscript")
    if not os.path.isfile(model_ckpt):
        raise FileNotFoundError(f"Head detection checkpoint not found: '{model_ckpt}'")
    model = YOLO(model_ckpt)
    logger.info("Loaded head detection model from '%s'.", model_ckpt)
    return model


def detect_heads_from_video(
    clip_path: str,
    output_dir: str,
    conf_thr: float,
    iou: float,
    tracker: Optional[str] = None,
    verbose: bool = False,
) -> None:
    """Run YOLO head detection and BotSort tracking on a single video.

    For each frame, detections (track IDs + bounding boxes in xyxy + conf
    format) are written to an LMDB file at::

        {output_dir}/{video_name}/head_detections.lmdb

    Frames with no detections are recorded with the sentinel value ``-999``.

    Parameters
    ----------
    clip_path:
        Path to the input video file.
    output_dir:
        Root output directory.  A sub-directory named after the video is
        created automatically.
    conf_thr:
        Minimum detection confidence threshold (0–1).
    iou:
        IoU threshold for non-maximum suppression.
    tracker:
        Path to a custom tracker YAML config.  Defaults to the BotSort config
        bundled with the checkpoints (``botsort_custom.yaml``).
    verbose:
        If ``True``, print YOLO's per-frame output.
    """
    video_name = os.path.splitext(os.path.basename(clip_path))[0]
    video_out_dir = os.path.join(output_dir, video_name)
    os.makedirs(video_out_dir, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tracker_cfg = tracker or _TRACKER_CONFIG_PATH

    extraction_io = FeatureExtractionManagerLMDB(
        output_dir=video_out_dir,
        file_name="head_detections",
    )

    start_time = time.time()
    try:
        model = load_model()
        cap = cv2.VideoCapture(clip_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: '{clip_path}'")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sentinel = {"head_id": np.array([-999]), "head_bbox": np.array([-999])}

        for frame_idx in tqdm(range(1, frame_count + 1),
                              desc=f"Detecting heads in '{video_name}'"):
            success, image = cap.read()
            image_key = f"frame_{frame_idx:08d}"

            if not success:
                extraction_io.dump(image_key, sentinel)
                continue

            results = model.track(
                image,
                tracker=tracker_cfg,
                persist=True,
                conf=conf_thr,
                iou=iou,
                classes=[0],
                device=device,
                verbose=verbose,
            )

            try:
                ids = results[0].boxes.id.int().tolist()
                # columns: [x1, y1, x2, y2, conf]
                boxes = results[0].boxes.data[:, [0, 1, 2, 3, 5]].tolist()
                out = {
                    "head_id": np.array(ids),
                    "head_bbox": np.array(boxes),
                }
            except (AttributeError, IndexError):
                # No detections in this frame (boxes.id is None, etc.)
                out = sentinel

            extraction_io.dump(image_key, out)

        cap.release()
        gc.collect()

    finally:
        extraction_io.collect()
        elapsed = (time.time() - start_time) / 60
        logger.info("Detection finished in %.2f min.", elapsed)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_head_tracks(
    clip_path: str,
    output_dir: str,
    conf_thr: float = 0.3,
    iou: float = 0.5,
    tracker: Optional[str] = None,
    verbose: bool = False,
    filter_head_size: int = 80,
    interpolate: bool = True,
    smooth: bool = True,
    smooth_window_size: int = 5,
) -> None:
    """Detect, track, and save head bounding-box tracks for a video clip.

    This is the main entry point for Stage 1 of the OmniHead pipeline.  It
    runs YOLO detection + BotSort tracking, assembles continuous tracks,
    and writes them to disk.

    Output layout::

        {output_dir}/{video_name}/
        ├── head_detections.lmdb
        └── tracks/
            ├── track_head_0001_start_<frame>_end_<frame>.npy
            └── ...

    Parameters
    ----------
    clip_path:
        Path to the input video file (MP4, AVI, …).
    output_dir:
        Root directory for all outputs.
    conf_thr:
        YOLO detection confidence threshold (default 0.3).
    iou:
        IoU threshold for non-maximum suppression (default 0.5).
    tracker:
        Path to a custom tracker YAML config, or ``None`` to use the default
        BotSort config bundled with the checkpoints.
    verbose:
        Forward YOLO's verbose flag to suppress/enable per-frame logs.
    filter_head_size:
        Minimum average bounding box width (in pixels) for filtering tracks.
    interpolate:
        Whether to interpolate missing detections.
    smooth:
        Whether to smooth bounding box trajectories.
    smooth_window_size:
        Number of frames in the smoothing window.
    """
    video_name = os.path.splitext(os.path.basename(clip_path))[0]

    detect_heads_from_video(
        clip_path=clip_path,
        output_dir=output_dir,
        conf_thr=conf_thr,
        iou=iou,
        tracker=tracker,
        verbose=verbose,
    )

    lmdb_path = os.path.join(output_dir, video_name, "head_detections.lmdb")
    tracks = generate_tracks(
        head_detection_path=lmdb_path,
        filter_head_size=filter_head_size,
        interpolate=interpolate,
        smooth=smooth,
        smooth_window_size=smooth_window_size,
    )
    save_tracks(tracks, output_path=os.path.join(output_dir, video_name, "tracks"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Stage 1: Detect and track heads in a video clip.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--clip_path", required=True, help="Path to the input video clip.")
    parser.add_argument("--output_dir", required=True, help="Root output directory.")
    parser.add_argument("--tracker", default=None,
                        help="Custom tracker YAML config (default: BotSort bundled config).")
    parser.add_argument("--conf_thr", type=float, default=0.3,
                        help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="IoU threshold for NMS.")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable YOLO per-frame verbose output.")
    parser.add_argument("--filter_head_size", type=int, default=80,
                        help="Minimum average bounding box width (in pixels) for filtering tracks.")
    parser.add_argument("--interpolate", type=bool, default=True,
                        help="Whether to interpolate missing detections.")
    parser.add_argument("--smooth", type=bool, default=True,
                        help="Whether to smooth bounding box trajectories.")
    parser.add_argument("--smooth_window_size", type=int, default=5,
                        help="Number of frames in the smoothing window.")

    args = parser.parse_args()
    extract_head_tracks(
        clip_path=args.clip_path,
        output_dir=args.output_dir,
        tracker=args.tracker,
        conf_thr=args.conf_thr,
        iou=args.iou,
        verbose=args.verbose,
        filter_head_size=args.filter_head_size,
        interpolate=args.interpolate,
        smooth=args.smooth,
        smooth_window_size=args.smooth_window_size,
    )
