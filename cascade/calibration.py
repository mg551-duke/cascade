from __future__ import annotations

import numpy as np

from .metrics import reliability_bins


def reliability_diagram_data(logits: np.ndarray, labels: np.ndarray, num_bins: int = 15) -> list[dict]:
    return reliability_bins(logits, labels, num_bins=num_bins)

