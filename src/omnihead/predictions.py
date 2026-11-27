# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

"""OmniHead per-frame prediction dataclass.

Wraps the raw model outputs stored in LMDB and applies the appropriate
transformation to each task:

* **softmax** — head gesture, expression, blink, saccade
* **sigmoid** — action units (independent binary classifiers)
* **tanh**    — valence / arousal (continuous regression, range ``[-1, 1]``)
* **L2-norm** — gaze (already a unit vector; re-normalised for safety)

Usage
-----
::

    raw = load_omnihead_lmdb(lmdb_path)[frame_idx]
    pred = OmniHeadPrediction.from_raw(raw)

    print(pred.predicted_expression)       # e.g. "Happy"
    print(pred.valence)                    # e.g. 0.42
    print(pred.action_unit_dict)           # {"jaw drop": 0.87, ...}
    print(pred.head_gesture_probs)         # np.ndarray (6,)

Label ordering follows the training convention (identical to
:mod:`omnihead.draw_omnihead`):

.. code-block:: text

    head_gesture : [None, Nod, Shake, Tilt, Turn, Up_down]   (6)
    expression   : [Neutral, Anger, Disgust, Fear,
                    Happy, Sad, Surprise, Other]              (8)
    blink        : [No Blink, Blink]                          (2)
    saccade      : [No Saccade, Saccade]                      (2)
    valence_arousal: [Valence, Arousal]                       (2)
    action_unit  : [inner brow raiser, outer brow raiser,
                    brow lowerer, cheek raiser,
                    lid tightener, upper lip raiser,
                    lip corner puller, lip corner depressor,
                    lip tightener, lip pressor,
                    lips part, jaw drop]                      (12)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

# ── Label definitions (kept in sync with draw_omnihead.py) ─────────────────────

HEAD_GESTURE_LABELS: List[str] = ["None", "Nod", "Shake", "Tilt", "Turn", "Up_down"]
EXPRESSION_LABELS:   List[str] = ["Neutral", "Anger", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Other"]
BLINK_LABELS:        List[str] = ["No Blink", "Blink"]
SACCADE_LABELS:      List[str] = ["No Saccade", "Saccade"]
VA_LABELS:           List[str] = ["Valence", "Arousal"]
AU_LABELS:           List[str] = [
    "AU1 (inner brow raiser)",
    "AU2 (outer brow raiser)",
    "AU4 (brow lowerer)",
    "AU6 (cheek raiser)",
    "AU7 (lid tightener)",
    "AU10 (upper lip raiser)",
    "AU12 (lip corner puller)",
    "AU15 (lip corner depressor)",
    "AU23 (lip tightener)",
    "AU24 (lip pressor)",
    "AU25 (lips part)",
    "AU26 (jaw drop)"
]

# ── Math helpers ────────────────────────────────────────────────────────────────

def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).flatten()
    e = np.exp(x - x.max())
    return e / (e.sum() + 1e-8)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float32).flatten()))


def _tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(np.asarray(x, dtype=np.float32).flatten())


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).flatten()
    norm = np.linalg.norm(x)
    return x / norm if norm > 1e-8 else x


# ── Dataclass ───────────────────────────────────────────────────────────────────

@dataclass
class OmniHeadPrediction:
    """Per-frame OmniHead predictions with task-appropriate transformations applied.

    All array fields have a fixed semantic ordering matching the label lists
    exported from this module (``HEAD_GESTURE_LABELS``, ``EXPRESSION_LABELS``, …).

    Attributes
    ----------
    head_gesture_probs:
        ``(6,) float32`` softmax probabilities over
        ``["None", "Nod", "Shake", "Tilt", "Turn", "Up_down"]``.
    expression_probs:
        ``(8,) float32`` softmax probabilities over
        ``["Neutral", "Anger", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Other"]``.
    blink_probs:
        ``(2,) float32`` softmax probabilities over ``["No Blink", "Blink"]``.
    saccade_probs:
        ``(2,) float32`` softmax probabilities over ``["No Saccade", "Saccade"]``.
    action_unit_probs:
        ``(12,) float32`` independent sigmoid activations, one per AU in
        ``AU_LABELS`` order.  Values are in ``[0, 1]``.
    valence_arousal:
        ``(2,) float32`` continuous regression values after ``tanh``, in
        ``[-1, 1]``.  Index 0 is valence, index 1 is arousal.
    gaze:
        ``(3,) float32`` L2-normalised gaze direction vector in camera
        coordinates ``[gx, gy, gz]``.
    head_bbox:
        ``(4,) float32`` bounding box in ``[x1, y1, x2, y2]`` pixel
        coordinates (relative to the original frame).
    feature_map:
        ``(D,) float32`` spatially average-pooled encoder feature vector,
        or ``None`` when not available.
    token_embeddings:
        ``{task_name: (D,) float32}`` task-token embeddings from the
        cross-attention decoder, or an empty dict when not available.
    """

    # ── Core predictions ────────────────────────────────────────────────────────
    head_gesture_probs: np.ndarray   # (6,)  softmax → [0, 1], sums to 1
    expression_probs:   np.ndarray   # (8,)  softmax → [0, 1], sums to 1
    blink_probs:        np.ndarray   # (2,)  softmax → [0, 1], sums to 1
    saccade_probs:      np.ndarray   # (2,)  softmax → [0, 1], sums to 1
    action_unit_probs:  np.ndarray   # (12,) sigmoid → [0, 1] per AU
    valence_arousal:    np.ndarray   # (2,)  tanh    → [-1, 1]
    gaze:               np.ndarray   # (3,)  L2-normalised unit vector
    head_bbox:          np.ndarray   # (4,)  [x1, y1, x2, y2]

    # ── Optional embedding outputs ──────────────────────────────────────────────
    feature_map:       Optional[np.ndarray]   = field(default=None)
    token_embeddings:  Dict[str, np.ndarray]  = field(default_factory=dict)

    # ── Convenience properties ──────────────────────────────────────────────────

    @property
    def valence(self) -> float:
        """Valence score in ``[-1, 1]`` (negative = unpleasant, positive = pleasant)."""
        return float(self.valence_arousal[0])

    @property
    def arousal(self) -> float:
        """Arousal score in ``[-1, 1]`` (negative = calm, positive = excited)."""
        return float(self.valence_arousal[1])

    @property
    def blink_prob(self) -> float:
        """Probability that the person is blinking (scalar in ``[0, 1]``)."""
        return float(self.blink_probs[1])

    @property
    def saccade_prob(self) -> float:
        """Probability that a saccade is occurring (scalar in ``[0, 1]``)."""
        return float(self.saccade_probs[1])

    @property
    def is_blinking(self) -> bool:
        """``True`` when blink probability exceeds 0.65."""
        return self.blink_prob > 0.65

    @property
    def is_saccade(self) -> bool:
        """``True`` when saccade probability exceeds 0.65."""
        return self.saccade_prob > 0.65

    @property
    def predicted_expression(self) -> str:
        """Argmax expression label (e.g. ``"Happy"``)."""
        return EXPRESSION_LABELS[int(self.expression_probs.argmax())]

    @property
    def predicted_head_gesture(self) -> str:
        """Argmax head gesture label, excluding the ``"None"`` class.

        Returns ``"None"`` when that class has the highest probability.
        """
        return HEAD_GESTURE_LABELS[int(self.head_gesture_probs.argmax())]

    @property
    def action_unit_dict(self) -> Dict[str, float]:
        """Mapping from AU name → sigmoid activation in ``[0, 1]``."""
        return {label: float(self.action_unit_probs[i]) for i, label in enumerate(AU_LABELS)}

    @property
    def head_gesture_dict(self) -> Dict[str, float]:
        """Mapping from gesture name → softmax probability."""
        return {label: float(self.head_gesture_probs[i]) for i, label in enumerate(HEAD_GESTURE_LABELS)}

    @property
    def expression_dict(self) -> Dict[str, float]:
        """Mapping from expression name → softmax probability."""
        return {label: float(self.expression_probs[i]) for i, label in enumerate(EXPRESSION_LABELS)}

    # ── Factory ─────────────────────────────────────────────────────────────────

    @classmethod
    def from_raw(cls, raw: dict) -> "OmniHeadPrediction":
        """Build an :class:`OmniHeadPrediction` from a raw LMDB feature dict.

        Applies the task-specific transformation to each output key:

        * ``head_gesture``, ``expression``, ``blink``, ``saccade`` → **softmax**
        * ``action_unit`` → **sigmoid** (independent per-AU binary classifiers)
        * ``valence_arousal`` → **tanh** (continuous; range ``[-1, 1]``)
        * ``gaze`` → **L2-normalisation** (already unit, re-normalised for safety)
        * ``head_bbox`` → cast to ``float32``
        * ``feature_map``, ``token_*`` → cast to ``float32`` (no activation)

        Parameters
        ----------
        raw:
            A single-frame feature dict as returned by
            :func:`~omnihead.draw_omnihead.load_omnihead_lmdb` (value of
            the ``{frame_idx: dict}`` mapping).

        Returns
        -------
        OmniHeadPrediction

        Raises
        ------
        KeyError
            If any of the mandatory prediction keys is missing from *raw*.
        """
        _mandatory = ("head_gesture", "expression", "blink", "saccade",
                      "action_unit", "valence_arousal", "gaze", "head_bbox")
        missing = [k for k in _mandatory if k not in raw]
        if missing:
            raise KeyError(f"Missing mandatory keys in raw prediction dict: {missing}")

        # Collect optional token embeddings (keys starting with "token_").
        token_embeddings: Dict[str, np.ndarray] = {
            k.removeprefix("token_"): np.asarray(v, dtype=np.float32).flatten()
            for k, v in raw.items()
            if k.startswith("token_")
        }

        feature_map_raw = raw.get("feature_map")
        feature_map = (
            np.asarray(feature_map_raw, dtype=np.float32).flatten()
            if feature_map_raw is not None
            else None
        )

        return cls(
            head_gesture_probs = _softmax(raw["head_gesture"]),
            expression_probs   = _softmax(raw["expression"]),
            blink_probs        = _softmax(raw["blink"]),
            saccade_probs      = _softmax(raw["saccade"]),
            action_unit_probs  = _sigmoid(raw["action_unit"]),
            valence_arousal    = _tanh(raw["valence_arousal"]),
            gaze               = _l2_normalize(raw["gaze"]),
            head_bbox          = np.asarray(raw["head_bbox"], dtype=np.float32).flatten()[:4],
            feature_map        = feature_map,
            token_embeddings   = token_embeddings,
        )

    def __repr__(self) -> str:
        va = self.valence_arousal
        return (
            f"OmniHeadPrediction("
            f"expression={self.predicted_expression!r},"
            f"gesture={self.predicted_head_gesture!r}, "
            f"blink={self.blink_prob:.2f}, "
            f"saccade={self.saccade_prob:.2f}, "
            f"valence={va[0]:.2f}, arousal={va[1]:.2f})"
        )
