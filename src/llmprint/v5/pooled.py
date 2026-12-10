"""Small, independent probability correction reusing the existing LUSR pass."""

import numpy as np
from scipy.special import ndtr, softmax

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER

CLAUDE_COLUMNS = np.asarray(
    [i for i, name in enumerate(MODEL_LABELS) if MODEL_TO_PROVIDER[name] == "Anthropic"]
)


def pooled_specialist(vectors: np.ndarray, weights) -> np.ndarray:
    """Evaluate a fixed fitted GELU MLP with offline NumPy arrays."""
    centered = ((vectors - weights["mean"]) / weights["scale"]).astype(np.float32)
    hidden = centered @ weights["w0"].T + weights["b0"]
    logits = (hidden * ndtr(hidden)) @ weights["w1"].T + weights["b1"]
    return softmax(logits, axis=1)


def correct(base: np.ndarray, specialist: np.ndarray, mix: float = 0.30) -> np.ndarray:
    """Reallocate within Claude, preserving the total family probability."""
    if not 0 <= mix <= 1:
        raise ValueError("Specialist blend must be in [0, 1]")
    chosen = base[:, CLAUDE_COLUMNS]
    if chosen.shape != specialist.shape or not np.isfinite(specialist).all():
        raise ValueError("Incorrect specialist probability shape or values")
    if (specialist < 0).any() or not np.allclose(specialist.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid specialist distribution")
    result = base.copy()
    result[:, CLAUDE_COLUMNS] = (1 - mix) * chosen + mix * specialist * chosen.sum(
        1, keepdims=True
    )
    return result
