# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

"""OmniHead per-track feature extraction (Stage 2 of the pipeline).

For each head track produced by Stage 1 (:mod:`omnihead.extraction_head_tracks`),
this module runs the OmniHead model on sliding 16-frame windows and saves the
per-frame predictions to an LMDB file.

Predictions saved per frame
---------------------------
* ``head_gesture``    — (6,)   softmax logits
* ``blink``           — (2,)   softmax logits
* ``saccade``         — (2,)   softmax logits
* ``expression``      — (8,)   softmax logits
* ``action_unit``     — (12,)  per-AU logits
* ``valence_arousal`` — (2,)   continuous regression
* ``gaze``            — (3,)   unit-sphere gaze vector
* ``feature_map``     — (D,)   spatially pooled encoder features
* ``token_<task>``    — (D,)   task-token embeddings for each task
* ``head_bbox``       — (4,)   xyxy bounding box at the anchor frame

Output path convention::

    {output_dir}/omnihead_{track_name}.lmdb

Entry point
-----------
``extract_omnihead(clip_path, head_track_path, output_dir, ...)``
"""

import argparse
import logging
import os
import time
from typing import Optional

import numpy as np
import torch
from dotenv import load_dotenv
from torchvision.transforms import Compose
from tqdm import tqdm

from omnihead.extraction.dataset import AnnotationNPY, TransformBase, VideoDataset
from omnihead.extraction.extraction_manager_lmdb import FeatureExtractionManagerLMDB
from omnihead.model import create_model_finetune, register_feature_hooks
from omnihead.transforms import (
    BboxReshape,
    Concatenate,
    Crop,
    Normalize,
    ToImage,
    ToTensor,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment / configuration
# ---------------------------------------------------------------------------

load_dotenv()

_CHECKPOINTS_DIR = os.getenv("CHECKPOINTS_DIR")
_DEFAULT_MODEL_CKPT = (
    os.path.join(_CHECKPOINTS_DIR, "omnihead_finetuned.pt")
    if _CHECKPOINTS_DIR
    else None
)

_IMG_MEAN = [0.485, 0.456, 0.406]
_IMG_STD = [0.229, 0.224, 0.225]

#: Default image transform pipeline applied to each 16-frame crop window.
DEFAULT_TRANSFORM = Compose(
    [
        BboxReshape(square=True, ratio=0.1),
        ToImage(),
        Crop(output_size=224),
        Concatenate(),
        ToTensor(),
        Normalize(mean=_IMG_MEAN, std=_IMG_STD),
    ]
)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(ckpt_path: Optional[str], device: str) -> torch.nn.Module:
    """Load the OmniHead fine-tuned model from a checkpoint.

    Parameters
    ----------
    ckpt_path:
        Path to the ``.pt`` checkpoint.  Falls back to the path derived from
        ``CHECKPOINTS_DIR`` when ``None``.
    device:
        PyTorch device string (e.g. ``"cuda"`` or ``"cpu"``).

    Returns
    -------
    torch.nn.Module
        Model in evaluation mode, moved to *device*.

    Raises
    ------
    EnvironmentError
        If neither *ckpt_path* nor ``CHECKPOINTS_DIR`` is set.
    FileNotFoundError
        If the resolved checkpoint path does not exist.
    """
    resolved = ckpt_path or _DEFAULT_MODEL_CKPT
    if not resolved:
        raise EnvironmentError(
            "No checkpoint path provided and CHECKPOINTS_DIR is not set. "
            "Pass --checkpoint_path or set the CHECKPOINTS_DIR env variable."
        )
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"OmniHead checkpoint not found: '{resolved}'")

    model = create_model_finetune(checkpoint_path=resolved)
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_omnihead(
    clip_path: str,
    head_track_path: str,
    output_dir: Optional[str] = None,
    images_path: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 10,
    checkpoint_path: Optional[str] = None,
) -> None:
    """Extract OmniHead predictions for a single head track.

    Loads the head track (``.npy``), builds a :class:`~omnihead.extraction.dataset.VideoDataset`
    with 16-frame sliding windows, runs the OmniHead model, and writes the
    per-frame predictions to an LMDB file.

    The prediction at each anchor frame is taken as the **middle frame** of
    the 16-frame window (index ``T//2 - 1`` for even ``T``).

    Parameters
    ----------
    clip_path:
        Path to the source video file.
    head_track_path:
        Path to a track ``.npy`` file produced by
        :func:`~omnihead.extraction_head_tracks.save_tracks`.
    output_dir:
        Directory where the output LMDB is written.  Defaults to the
        directory containing *head_track_path*.
    images_path:
        Optional path to a JSON mapping frame keys → image paths, enabling
        extraction from pre-decoded image folders instead of the video.
    batch_size:
        DataLoader batch size (default 32).
    num_workers:
        Number of DataLoader worker processes (default 10).
    checkpoint_path:
        Path to the model ``.pt`` checkpoint.  Falls back to
        ``$CHECKPOINTS_DIR/omnihead_finetuned.pt`` when ``None``.
    """
    track_name = os.path.splitext(os.path.basename(head_track_path))[0]
    if output_dir is None:
        output_dir = os.path.dirname(head_track_path)
    os.makedirs(output_dir, exist_ok=True)

    head_track = np.load(head_track_path, allow_pickle=True).item()
    image_keys = sorted(head_track.keys())

    extraction_io = FeatureExtractionManagerLMDB(
        output_dir,
        file_name=track_name.replace("track_", "omnihead_"),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(checkpoint_path, device=device)
    collected_outputs, handles = register_feature_hooks(model, window_size=16)

    start_time = time.time()
    try:
        dataset = VideoDataset(
            image_keys=image_keys,
            video_path=clip_path,
            images_path=images_path,
            window_size=16,
            transforms=DEFAULT_TRANSFORM,
            additional_annotation=[
                AnnotationNPY(
                    file_path=head_track_path,
                    transform=TransformBase(
                        in_feature_key="head_bbox_xyxy",
                        out_feature_key="head_bbox",
                        invalide_value=np.array([0, 0, 0, 0], dtype=np.float32),
                    ),
                )
            ],
        )

        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

        for sample in tqdm(dataloader, desc=f"OmniHead extraction — {track_name}"):
            with torch.no_grad():
                pred = model(sample["images"].to(device))

            pred.update(collected_outputs)
            pred["head_bbox"] = sample["head_bbox"]

            # Move all predictions to CPU numpy and pick the anchor (middle) frame.
            for key in list(pred.keys()):
                arr = pred[key].cpu().numpy()
                t = arr.shape[1]
                # For even T, pick the left-of-centre frame (matches training convention).
                mid = (t // 2) if (t == 1 or t % 2 != 0) else (t // 2) - 1
                pred[key] = arr[:, mid, :]

            for idx, frame_key in enumerate(sample["frame_key"]):
                extraction_io.dump(str(frame_key), {k: pred[k][idx] for k in pred})

    finally:
        for h in handles:
            h.remove()
        extraction_io.collect()
        elapsed = (time.time() - start_time) / 3600
        logger.info("Extraction finished in %.2f h.", elapsed)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Stage 2: Extract OmniHead predictions for a single head track.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--clip_path", required=True,
                        help="Path to the source video clip.")
    parser.add_argument("--head_track_path", required=True,
                        help="Path to a track .npy file (output of extraction_head_tracks).")
    parser.add_argument("--output_dir", default=None,
                        help="Output directory (default: same dir as head_track_path).")
    parser.add_argument("--images_path", default=None,
                        help="JSON mapping frame keys → image paths (alternative to video).")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="DataLoader batch size.")
    parser.add_argument("--num_workers", type=int, default=10,
                        help="Number of DataLoader workers.")
    parser.add_argument("--checkpoint_path", default=None,
                        help="Path to the OmniHead .pt checkpoint.")

    args = parser.parse_args()
    extract_omnihead(
        clip_path=args.clip_path,
        head_track_path=args.head_track_path,
        output_dir=args.output_dir,
        images_path=args.images_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        checkpoint_path=args.checkpoint_path,
    )


if __name__ == "__main__":
    main()
