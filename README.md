# OmniHead [CVPR 2026 Findings]— A Unified Model for Dynamic Nonverbal Facial Behaviors

<p align="center">
  <img src="data/omnihead_asset.gif" alt="OmniHead demo" width="720"/>
</p>

> **OmniHead** is a unified video model for analysis of nonverbal facial behavior.
> Given a video, it detects and tracks all heads, then predicts per-frame:
> **head gestures**, **blinks**, **saccades**, **facial expressions**, **action units**, **valence/arousal**, and **gaze direction**.

<p align="center">
  <a href="https://openaccess.thecvf.com/content/CVPR2026F/html/Vuillecard_OmniHead_A_Unified_Model_for_Dynamic_Nonverbal_Facial_Behaviors_CVPRF_2026_paper.html"><img src="https://img.shields.io/badge/Paper-CVPR%202026%20Findings-blue" alt="Paper"/></a>
  <a href="https://huggingface.co/Idiap/OmniHead"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-OmniHead-yellow" alt="OmniHead checkpoint"/></a>
  <a href="https://huggingface.co/Idiap/HeadTracking"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-Head%20Tracking-yellow" alt="Head tracking checkpoint"/></a>
  <img src="https://img.shields.io/badge/Dataset-coming%20soon-lightgrey" alt="Dataset (coming soon)"/>
</p>

---

## Table of Contents

- [Model Overview](#model-overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [Checkpoints](#checkpoints)
- [Quick Start — Python API](#quick-start--python-api)
- [CLI Usage](#cli-usage)
- [Outputs](#outputs)
- [Datasets](#datasets)
- [Models](#models)
- [License](#license)
- [Citation](#citation)

---

## Model Overview

OmniHead demo is a **two-stage** pipeline:

### Stage 1 — Head Detection & Tracking

A custom YOLO model (`yolo11m_merged.torchscript`) detects heads frame-by-frame using the BotSort tracker.
Raw detections are stored in LMDB, then assembled into per-identity tracks with optional interpolation and smoothing.

### Stage 2 — OmniHead Feature Extraction

`OmniHead` processes 16-frame sliding windows cropped around each tracked head:

| Component | Details |
|-----------|---------|
| **Encoder** | Swin3D — takes `(B, T, C, H, W)` clips |
| **Decoder** | `FaceDecoder` — DETR-style cross-attention; one learned query token per task |
| **Heads** | Per-task MLP heads, each projecting a token to its output space |

### Inputs & Outputs

**Input:** any video file (H.264 MP4 recommended; other formats are re-encoded automatically).

**Output per frame per tracked head:**

| Key | Shape | Description |
|-----|-------|-------------|
| `head_gesture` | `(6,)` | Softmax probabilities — None, Nod, Shake, Tilt, Turn, Up_down |
| `blink` | `(2,)` | Softmax probabilities — No Blink, Blink |
| `saccade` | `(2,)` | Softmax probabilities — No Saccade, Saccade |
| `expression` | `(8,)` | Softmax probabilities — Neutral, Anger, Disgust, Fear, Happy, Sad, Surprise, Other |
| `action_unit` | `(12,)` | Per-AU logits — 12 AUs (inner brow raiser, outer brow raiser, brow lowerer, …, jaw drop) |
| `valence_arousal` | `(2,)` | Continuous regression — valence, arousal |
| `gaze` | `(3,)` | Unit-sphere gaze direction vector |
| `feature_map` | `(D,)` | Spatially pooled encoder features |
| `token_<task>` | `(D,)` | Task-token embeddings for each task |
| `head_bbox` | `(4,)` | Bounding box `[x1, y1, x2, y2]` at the anchor frame |

---

## Requirements

- **Python** 3.9 – 3.10
- **PyTorch** ≥ 2.1 (CPU) or with CUDA 12.1 / 12.4
- **ffmpeg** ≥ 4.2 (available on `$PATH`)
- [pixi](https://pixi.sh) (recommended environment manager)

---

## Installation

We use [**pixi**](https://pixi.sh) for fully reproducible environments. Install pixi first:

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

Then clone the repo and install (see [Checkpoints](#checkpoints) for model weights):

```bash
git lfs install   # only needed once per machine
git clone https://github.com/idiap/omnihead.git
cd omnihead

# Then install dependencies and the package itself with pixi(recommended):
# For CPU (default — works on Linux and macOS Apple Silicon)
pixi install

# For CUDA 12.1 (Linux only)
pixi install -e cu121

# For CUDA 12.4 (Linux only)
pixi install -e cu124
```

**Note**: The code depends on ffmpeg = ">=4.2" for video processing, make sure it's installed and available on your system's `$PATH`:


---

## Checkpoints

The model weights are not stored in this repository; they are hosted on Hugging Face (see [Models](#models)):

- **OmniHead** — [Idiap/OmniHead](https://huggingface.co/Idiap/OmniHead)
- **Head tracking** — [Idiap/HeadTracking](https://huggingface.co/Idiap/HeadTracking)

### Option A — download script (recommended)

From the root of the cloned repository, run:

```bash
bash setup.sh                    # downloads into ./checkpoints (or $CHECKPOINTS_DIR if set)
bash setup.sh /path/to/ckpts     # or into a custom directory
```

The script only needs `curl`, skips files that are already present, and places each file where the code expects it.
If a repository requires authentication, create an access token at
<https://huggingface.co/settings/tokens> and export it first:

```bash
export HF_TOKEN=hf_xxx
bash setup.sh
```

### Option B — manual download

With the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) (`pip install -U huggingface_hub`):

```bash
# OmniHead model
hf download Idiap/OmniHead omnihead_finetuned.pt --local-dir checkpoints

# Head detection & tracking model
hf download Idiap/HeadTracking yolo11m_merged.torchscript config/botsort_custom.yaml --local-dir checkpoints/models_head_tracks
```

Alternatively, download the files from the model pages in your browser and place them as shown below.

After downloading, the checkpoints directory should look like:

```
checkpoints/
├── omnihead_finetuned.pt                        # OmniHead model weights
└── models_head_tracks/
    ├── yolo11m_merged.torchscript               # YOLO head detector
    └── config/
        └── botsort_custom.yaml                  # BotSort tracker config
```

The `.env` file at the project root sets `CHECKPOINTS_DIR=./checkpoints` — this is loaded
automatically at runtime. You can override it:

```bash
export CHECKPOINTS_DIR=/path/to/your/checkpoints
```

---

## Quick Start — Python API

We strongly recommend using a GPU for OmniHead extraction

```python
import os
from omnihead import (
    read_and_standardize_video_info,
    extract_head_tracks,
    draw_head_tracks,
    extract_omnihead,
    draw_omnihead,
)

# ── Paths ────────────────────────────────────────────────────────────────────
clip_path  = "data/my_video.mp4"
output_dir = "./outputs"
video_name = os.path.basename(clip_path).split(".")[0]

# ── Step 1: detect and track heads ───────────────────────────────────────────
extract_head_tracks(
    clip_path=clip_path,
    output_dir=output_dir,
    conf_thr=0.5,           # YOLO confidence threshold
    iou=0.5,                # tracker IOU threshold
    filter_head_size=100,   # discard tracks smaller than 100 px
    interpolate=True,       # fill missing detections
    smooth=True,            # moving-average smoothing
    smooth_window_size=5,
)

# Optional: visualize raw bounding-box tracks
draw_head_tracks(
    clip_path=clip_path,
    lmdb_path=os.path.join(output_dir, video_name, "head_detections.lmdb"),
    output_path=os.path.join(output_dir, video_name, "head_tracks.mp4"),
)

# ── Steps 2 & 3: extract OmniHead predictions + render visualization ─────────
tracks_dir = os.path.join(output_dir, video_name, "tracks")
tracks = [f for f in os.listdir(tracks_dir) if f.startswith("track_head_") and f.endswith(".npy")]

for head_track in tracks:
    
    head_track_path = os.path.join(tracks_dir, head_track)
    track_id        = head_track.split("_")[2]

    # Run the OmniHead model → saves predictions to an LMDB file
    extract_omnihead(
        clip_path=clip_path,
        head_track_path=head_track_path,
        output_dir=tracks_dir,
        batch_size=32,      # 32 fits comfortably in 24 GB VRAM
        num_workers=10,
    )

    # Render a side-by-side visualization video
    draw_omnihead(
        clip_path=clip_path,
        lmdb_path=head_track_path.replace("track_", "omnihead_").replace(".npy", ".lmdb"),
        output_path=os.path.join(output_dir, video_name, f"omnihead_head_{track_id}.mp4"),
        padding_ratio=0.2,
    )
```

### Reading predictions from LMDB

OmniHead stores raw model outputs in LMDB files.
Use `FeatureExtractionManagerLMDB` to read them, then wrap each frame with
`OmniHeadPrediction` to get properly normalised values (softmax / sigmoid /
tanh / L2) and typed convenience properties.

```python
from omnihead import OmniHeadPrediction, FeatureExtractionManagerLMDB

lmdb_path = "outputs/my_video/tracks/omnihead_head_0001_0_600.lmdb"
```

#### Option A — iterate over all frames

```python
# Read all frame keys (uses the stored __keys__ index; O(1))
frame_keys = FeatureExtractionManagerLMDB.read_keys(lmdb_path)

# Open once, read many frames efficiently
env = FeatureExtractionManagerLMDB.get_env(lmdb_path)
try:
    for frame_key in frame_keys:
        raw  = FeatureExtractionManagerLMDB.read_features_from_env(env, frame_key)
        pred = OmniHeadPrediction.from_raw(raw)

        print(
            f"{frame_key} | "
            f"expression={pred.predicted_expression:<10} "
            f"gesture={pred.predicted_head_gesture:<8} "
            f"blink={pred.blink_prob:.2f}  "
            f"valence={pred.valence:+.2f}  arousal={pred.arousal:+.2f}"
        )
finally:
    env.close()
```

#### Option B — random access to a single frame

```python
# Read one frame by key (opens and closes the env internally)
raw  = FeatureExtractionManagerLMDB.read_features(lmdb_path, "frame_00000042")
pred = OmniHeadPrediction.from_raw(raw)
```

#### Available fields after `OmniHeadPrediction.from_raw(raw)`

| Field / Property | Type | Range | Description |
|---|---|---|---|
| `head_gesture_probs` | `ndarray (6,)` | `[0, 1]` | Softmax — None, Nod, Shake, Tilt, Turn, Up_down |
| `expression_probs` | `ndarray (8,)` | `[0, 1]` | Softmax — Neutral, Anger, Disgust, Fear, Happy, Sad, Surprise, Other |
| `blink_probs` | `ndarray (2,)` | `[0, 1]` | Softmax — No Blink, Blink |
| `saccade_probs` | `ndarray (2,)` | `[0, 1]` | Softmax — No Saccade, Saccade |
| `action_unit_probs` | `ndarray (12,)` | `[0, 1]` | Sigmoid, independent per AU |
| `valence_arousal` | `ndarray (2,)` | `[-1, 1]` | tanh — index 0 = valence, index 1 = arousal |
| `gaze` | `ndarray (3,)` | unit | L2-normalised gaze vector `[gx, gy, gz]` |
| `head_bbox` | `ndarray (4,)` | px | Bounding box `[x1, y1, x2, y2]` |
| `feature_map` | `ndarray (D,)` | — | Spatially pooled encoder features (optional) |
| `token_embeddings` | `dict[str, ndarray]` | — | Task-token embeddings (optional) |
| `.predicted_expression` | `str` | — | Argmax expression label |
| `.predicted_head_gesture` | `str` | — | Argmax gesture label |
| `.valence` / `.arousal` | `float` | `[-1, 1]` | Scalar shortcuts |
| `.blink_prob` / `.saccade_prob` | `float` | `[0, 1]` | Scalar shortcuts |
| `.is_blinking` / `.is_saccade` | `bool` | — | Threshold at 0.65 |
| `.action_unit_dict` | `dict[str, float]` | `[0, 1]` | `{AU name → activation}` |
| `.expression_dict` | `dict[str, float]` | `[0, 1]` | `{label → probability}` |
| `.head_gesture_dict` | `dict[str, float]` | `[0, 1]` | `{label → probability}` |

---

## CLI Usage

### Run the full demo pipeline

```bash
pixi run -e cu121 python demo.py \
    --clip_path data/my_video.mp4 \
    --output_dir ./outputs \
    --tracker_conf_thr 0.5 \
    --tracker_iou 0.5 \
    --tracker_filter_head_size 100 \
    --omnihead_batch_size 32 \
    --omnihead_num_workers 10
```

### Run individual stages

**Stage 1 — Head detection & tracking:**

```bash
pixi run -e cu121 python -m omnihead.extraction_head_tracks \
    --clip_path data/my_video.mp4 \
    --output_dir ./outputs \
    --conf_thr 0.5 \
    --iou 0.5
```

**Stage 2 — OmniHead feature extraction (single track):**

```bash
pixi run -e cu121 python -m omnihead.extraction_omnihead \
    --clip_path data/my_video.mp4 \
    --head_track_path outputs/my_video/tracks/track_head_0001_0_600.npy \
    --output_dir outputs/my_video/tracks \
    --batch_size 32 \
    --num_workers 10
```

---

## Outputs

After running the pipeline on a video `my_video.mp4`, the output directory looks like:

```
outputs/
└── my_video/
    ├── my_video.mp4                          # re-encoded source video
    ├── head_detections.lmdb                  # raw per-frame YOLO detections
    ├── head_tracks.mp4                       # bounding-box visualization
    ├── omnihead_head_0001.mp4                # per-track-id prediction visualization
    └── tracks/
        ├── track_head_0001_<start>_<end>.npy # head track (bboxes)
        └── omnihead_head_0001_<start>_<end>.lmdb  # OmniHead predictions
```

The visualization video renders a two-panel layout:

```
+------------------+----------------------------------+
|                  | Facial Expression                |
|   Head crop      +----------------------------------+
|  (square)        | Action Units                     |
|  with gaze       +----------------------------------+
|  arrow           | Valence / Arousal                |
|  + sphere inset  +----------------------------------+
|                  | Head Gesture                     |
|                  +----------------------------------+
|                  | Blink / Saccade                  |
+------------------+----------------------------------+
```

--

## Datasets

The model was trained on a combination of publicly available datasets covering a wide range of nonverbal behaviors, head poses, and recording conditions:
| Dataset | Behaviors | Size | License |
|---------|-----------|------|---------|
| [CelebV-HQ](https://celebv-hq.github.io/) | Unlabelled used for pretraining | 35k clips (~6M frames) | ?? |
| [s-Aff-Wild2](https://sites.google.com/view/dimitrioskollias/databases/aff-wild2) | Facial expressions, valence/arousal, Action Units | ~594 videos (~168k frames) | CC BY-NC-SA 4.0 |
| [Gaze360](https://github.com/erkil1452/gaze360) | Gaze direction |  ~150k frames | CC BY-NC-SA 4.0 |
| [CCDb-HG](https://huggingface.co/datasets/CardiffVisualComputing/CCDb) | [Head gestures](https://zenodo.org/records/13927536) | 115 videos (~1M frames) | CC BY-NC-SA 4.0 |
| [VAT](https://github.com/ejcgt/attention-target-detection) | [Head Gesture, Saccade and Blink]() | 606 videos (~70K frames) | CC BY-NC-SA 4.0 |

**Annotations release** Head gesture, saccade and blink annotations in the wild will be released separately in the future on [video attention target (VAT)](https://github.com/ejcgt/attention-target-detection) dataset and [ChildPlay](https://zenodo.org/records/8252535) dataset

---

## Models

Two models are used in this work, both hosted on Hugging Face:

| Model | Task | Architecture | License |
|-------|------|--------------|---------|
| [OmniHead](https://huggingface.co/Idiap/OmniHead) | Nonverbal facial behaviors (expressions, AUs, valence/arousal, gaze, head gestures, blink, saccade) | Swin3D encoder + DETR-style decoder | CC BY-NC-SA 4.0 |
| [Head Tracking](https://huggingface.co/Idiap/HeadTracking) | Head detection & tracking | YOLO11m + BotSort | CC BY-NC-SA 4.0 / MIT |

---

## License

This project uses a dual licensing structure covering the code and model weights separately.

**Code — AGPL-3.0-only**
The source code is released under the GNU Affero General Public License v3.0. Any modifications or derivative works must be open-sourced under the same license, including when the software is deployed as a network service.

**Model Weights — CC BY-NC-SA 4.0**
The model weights are not distributed within this repository but are fetched dynamically at runtime and licensed under CC BY-NC-SA 4.0, which mandates non-commercial use and requires any fine-tuned or derivative models to be released under the same license terms.

---

## Citation

If you use OmniHead in your research, please cite:

```bibtex
@InProceedings{Vuillecard_2026_CVPR,
    author    = {Vuillecard, Pierre and Odobez, Jean-Marc},
    title     = {OmniHead: A Unified Model for Dynamic Nonverbal Facial Behaviors},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Findings},
    month     = {June},
    year      = {2026},
    pages     = {3553-3564}
}
```

---

## Acknowledgements

- [Video-Swin-Transformer](https://github.com/SwinTransformer/Video-Swin-Transformer) — Apache-2.0 Swin3D encoder backbone (initialized with [Omnivore](https://github.com/facebookresearch/omnivore) pretraining)
- [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLO head detector
- [pixi](https://pixi.sh) — reproducible environment management
