#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

# Download the OmniHead and head-tracking model weights from Hugging Face.
#
# Usage:
#   bash setup.sh [CHECKPOINTS_DIR]
#
# The target directory defaults to $CHECKPOINTS_DIR, or ./checkpoints if unset.
# Set HF_TOKEN if the repositories require authentication.

set -euo pipefail

CKPT_DIR="${1:-${CHECKPOINTS_DIR:-./checkpoints}}"
HF_URL="https://huggingface.co"

OMNIHEAD_REPO="Idiap/OmniHead"
HEADTRACK_REPO="Idiap/HeadTracking"

# download <repo> <remote_file> <local_path>
download() {
    local repo="$1" file="$2" dest="$3"
    if [[ -f "$dest" ]]; then
        echo "✔ $dest already exists, skipping"
        return
    fi
    mkdir -p "$(dirname "$dest")"
    echo "↓ $repo/$file -> $dest"
    local auth=()
    [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
    if ! curl -fL --progress-bar "${auth[@]}" \
        -o "$dest.part" "$HF_URL/$repo/resolve/main/$file"; then
        rm -f "$dest.part"
        echo "✘ Failed to download $repo/$file (set HF_TOKEN if the repo is gated)" >&2
        exit 1
    fi
    mv "$dest.part" "$dest"
}

# OmniHead model
download "$OMNIHEAD_REPO" "omnihead_finetuned.pt" \
    "$CKPT_DIR/omnihead_finetuned.pt"

# Head detection & tracking model
download "$HEADTRACK_REPO" "yolo11m_merged.torchscript" \
    "$CKPT_DIR/models_head_tracks/yolo11m_merged.torchscript"
download "$HEADTRACK_REPO" "config/botsort_custom.yaml" \
    "$CKPT_DIR/models_head_tracks/config/botsort_custom.yaml"

echo "Checkpoints ready in $CKPT_DIR"
