# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

import argparse
import os
from omnihead import (
    extract_head_tracks,
    extract_omnihead,
    draw_head_tracks,
    draw_omnihead,
    read_and_standardize_video_info
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Demo for OmniHead')
    parser.add_argument('--clip_path', type=str, required=True, help='Path to the input video clip')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Directory to save results')
    parser.add_argument('--tracker_conf_thr', type=float, default=0.5, help='Confidence threshold for head tracking')
    parser.add_argument('--tracker_iou', type=float, default=0.5, help='IOU threshold for head tracking')
    parser.add_argument('--tracker_filter_head_size', type=int, default=100, help='Filter head tracks smaller than this size (in pixels)')
    parser.add_argument('--tracker_interpolate', type=bool, default=True, help='Interpolate missing head detections')
    parser.add_argument('--tracker_smooth', type=bool, default=True, help='Smooth head tracks')
    parser.add_argument('--tracker_smooth_window_size', type=int, default=5, help='Window size for smoothing head tracks')
    parser.add_argument('--tracker_show_confidence', type=bool, default=False, help='Show confidence scores')
    parser.add_argument('--omnihead_batch_size', type=int, default=32, help='Batch size for omnihead feature extraction 32 good for rtx3090 24GB')
    parser.add_argument('--omnihead_num_workers', type=int, default=10, help='Number of workers for omnihead feature extraction')
    args = parser.parse_args()
    
    # The video needs to be in a compatible format (e.g., mp4 with H.264 codec)
    # The head tracking use opencv to read the video and PyAV for omnihead videoreader frame random access.
    # Re-encode the video and save it to the output directory
    video_name = os.path.basename(args.clip_path)
    video_name = video_name.rsplit('.', 1)[0] + ".mp4"
    read_and_standardize_video_info(args.clip_path, os.path.join(args.output_dir, video_name.split('.')[0], video_name))

    # Init paths
    args.clip_path = os.path.join(args.output_dir, video_name.split('.')[0], video_name)
    video_name = os.path.basename(args.clip_path).split('.')[0]
    
    # Detect and track the heads
    extract_head_tracks(
        clip_path=args.clip_path,
        output_dir=args.output_dir,
        conf_thr=args.tracker_conf_thr,
        iou=args.tracker_iou,
        filter_head_size=args.tracker_filter_head_size,
        interpolate=args.tracker_interpolate,
        smooth=args.tracker_smooth,
        smooth_window_size=args.tracker_smooth_window_size,
    )

    # Visualize the raw head tracks
    draw_head_tracks(
        clip_path=args.clip_path,
        lmdb_path=os.path.join(args.output_dir, video_name, 'head_detections.lmdb'),
        output_path=os.path.join(args.output_dir, video_name, 'head_tracks.mp4'),
        show_conf=args.tracker_show_confidence,
    )

    for head_track in os.listdir(os.path.join(args.output_dir, video_name, 'tracks')):
        
        if head_track.startswith('track_head_'):
            head_track_path = os.path.join(args.output_dir, video_name, 'tracks', head_track)
            track_id = head_track.split('_')[2]
            
            # Extract omnihead features
            extract_omnihead(
                clip_path=args.clip_path,
                head_track_path=head_track_path,
                output_dir=os.path.join(args.output_dir, video_name,'tracks'),
                batch_size=args.omnihead_batch_size,
                num_workers=args.omnihead_num_workers,
            )

            # Visualize the omnihead features
            draw_omnihead(
                clip_path=args.clip_path,
                lmdb_path=head_track_path.replace('track_', 'omnihead_').replace('.npy', '.lmdb'),
                output_path=os.path.join(args.output_dir, video_name, f'omnihead_head_{track_id}.mp4'),
                padding_ratio=0.2
            )