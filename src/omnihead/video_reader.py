# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Video I/O utilities backed by PyAV.

Provides:

* :class:`VideoReader` — random-access frame reader with efficient batch
  decoding via a single seek-and-forward-decode pass.
* :func:`remux_to_h264` — re-mux (or re-encode) a video to H.264 MP4 for
  broad compatibility.
"""

from typing import Union

import os
import json
import av
import numpy as np
import cv2


class VideoReader:
    """Random-access video reader backed by PyAV.

    Supports single-frame and batch frame access by 0-indexed frame number.
    The underlying container is kept open for the lifetime of the object,
    making it suitable for caching with :func:`functools.lru_cache` inside
    DataLoader workers.

    Parameters
    ----------
    path:
        Path to the video file.

    Examples
    --------
    >>> vr = VideoReader("clip.mp4")
    >>> frame = vr[0]                  # (H, W, 3) uint8 RGB
    >>> batch = vr[[0, 8, 15]]         # (3, H, W, 3) uint8 RGB
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self._container = av.open(path)
        self._stream = self._container.streams.video[0]
        self._fps: float = float(self._stream.average_rate)
        self._time_base: float = float(self._stream.time_base)

    def __del__(self) -> None:
        try:
            self._container.close()
        except Exception:
            pass

    def get_avg_fps(self) -> float:
        """Return the average frame rate of the video stream."""
        return self._fps

    def total_frames(self) -> int:
        """Return the total number of frames in the video stream."""
        return self._stream.frames
    
    def __getitem__(self, idx: Union[int, list]) -> np.ndarray:
        """Return frame(s) as ``uint8`` RGB arrays.

        Parameters
        ----------
        idx:
            A single ``int`` for one frame or a ``list[int]`` for a batch.
            Frame indices are **0-indexed**.

        Returns
        -------
        np.ndarray
            Shape ``(H, W, 3)`` for a single index, or ``(N, H, W, 3)`` for a
            list.

        Raises
        ------
        IndexError
            If one or more requested frames cannot be decoded.
        """
        if isinstance(idx, list):
            return self._get_batch(idx)
        return self._get_single(idx)

    def _get_single(self, idx: int) -> np.ndarray:
        """Seek to and decode a single frame.

        The seek targets the nearest keyframe at-or-before the requested PTS,
        then decodes forward until the closest frame is found.

        Parameters
        ----------
        idx:
            0-indexed frame number.
        """
        target_pts = int(idx / self._fps / self._time_base)
        self._container.seek(target_pts, stream=self._stream, backward=True, any_frame=False)
        closest: av.VideoFrame = None
        for frame in self._container.decode(self._stream):
            if frame.pts is None:
                continue
            closest = frame
            if frame.pts >= target_pts:
                break
        if closest is None:
            raise IndexError(f"Frame index {idx} out of range in '{self._path}'.")
        return closest.to_ndarray(format="rgb24")

    def _get_batch(self, indices: list) -> np.ndarray:
        """Decode multiple frames in a single seek-and-forward pass.

        Seeks once to the earliest requested frame, then reads forward
        collecting all requested frames.  For a contiguous or nearly-contiguous
        window this avoids repeated keyframe seeks and is O(1) seek cost instead
        of O(N).

        Parameters
        ----------
        indices:
            List of 0-indexed frame numbers.  Duplicates are handled; the
            result is returned in the same order as *indices*.

        Raises
        ------
        ValueError
            If *indices* is empty.
        IndexError
            If one or more frames cannot be decoded.
        """
        if not indices:
            raise ValueError("indices list must not be empty.")

        sorted_indices = sorted(set(indices))
        target_pts_list = [int(i / self._fps / self._time_base) for i in sorted_indices]
        first_pts = target_pts_list[0]
        last_pts = target_pts_list[-1]

        self._container.seek(first_pts, stream=self._stream, backward=True, any_frame=False)

        collected: dict = {}
        for frame in self._container.decode(self._stream):
            if frame.pts is None:
                continue
            for tpts in target_pts_list:
                if tpts not in collected and frame.pts >= tpts:
                    collected[tpts] = frame
            if frame.pts > last_pts and len(collected) == len(target_pts_list):
                break

        if len(collected) < len(target_pts_list):
            missing = [
                sorted_indices[i]
                for i, tpts in enumerate(target_pts_list)
                if tpts not in collected
            ]
            raise IndexError(f"Could not decode frames {missing} from '{self._path}'.")

        # Return in the original requested order.
        orig_pts = [int(i / self._fps / self._time_base) for i in indices]
        frames = [collected[tpts].to_ndarray(format="rgb24") for tpts in orig_pts]
        return np.stack(frames, axis=0)


def remux_to_h264(input_path: str, output_path: str) -> None:
    """Re-mux or re-encode a video to H.264 MP4.

    If the source stream is already H.264, packets are copied without
    re-encoding (fast stream copy).  Otherwise the video is decoded and
    re-encoded to ``libx264`` with ``yuv420p`` pixel format for maximum
    compatibility.

    Parameters
    ----------
    input_path:
        Path to the source video (any format supported by PyAV/FFmpeg).
    output_path:
        Path for the output H.264 MP4 file.  The parent directory must exist.
    """
    with av.open(input_path) as inp, av.open(output_path, "w") as out:
        in_stream = inp.streams.video[0]

        if in_stream.codec_context.name == "h264":
            # Fast path: stream copy without re-encoding.
            out_stream = out.add_stream(template=in_stream)
            for packet in inp.demux(in_stream):
                if packet.dts is None:
                    continue
                packet.stream = out_stream
                out.mux(packet)
        else:
            # Re-encode to H.264 with broad-compatibility settings.
            out_stream = out.add_stream("libx264", rate=in_stream.average_rate)
            out_stream.width = in_stream.width
            out_stream.height = in_stream.height
            out_stream.pix_fmt = "yuv420p"
            for frame in inp.decode(in_stream):
                for packet in out_stream.encode(frame):
                    out.mux(packet)
            # Flush encoder.
            for packet in out_stream.encode():
                out.mux(packet)

def read_and_standardize_video_info(input_video: str, output_video: str) -> dict:
    """ 
    Read the video using CV2 and save the video using CV2 . 
    Count the number of frames, the frame rate and the resolution of the video and save as metatdata. 
    """
    # make sure output_video is mp4 
    if not output_video.endswith(".mp4"):
        output_video = output_video.rsplit('.', 1)[0] + ".mp4"
    
    os.makedirs(os.path.dirname(output_video), exist_ok=True)
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file {input_video}")

    #frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Save the video using CV2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()

    meta_data = {
        "frame_count": frame_count,
        "fps": fps,
        "resolution": (width, height)
    }

    #count the frame with the VideoReader to make sure it is correct
    vr = VideoReader(output_video)
    total_frame = vr.total_frames()
    assert total_frame == frame_count, f"Frame count mismatch: {total_frame} vs {frame_count}"
    
    output_meta_path = output_video.rsplit('.', 1)[0] + '_meta.json'
    with open(output_meta_path, 'w') as f:
        json.dump(meta_data, f, indent=4)
    
    h264_path = output_video.replace(".mp4", "_h264.mp4")
    remux_to_h264(output_video, h264_path)
    os.remove(output_video)
    os.rename(h264_path, output_video)