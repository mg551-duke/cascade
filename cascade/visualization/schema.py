"""Trace dataclasses, schema constants, and semantic-labelling guardrails.

The guardrails enforce the project's central interpretation rule: hidden
activations must never be presented as BP messages, LLRs, qubit marginals, or
physical error probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

SCHEMA_VERSION = "1.0"
ARTIFACT_TYPE = "cascade_visualization_trace"

# Caveats embedded into every manifest.
SEMANTIC_WARNINGS: List[str] = [
    "Hidden features are not BP messages or LLRs.",
    "Edge probabilities are diagnostic probe outputs when present.",
    "Displayed recovery is a representative recovery, not the native CNN output.",
]

# User-facing names for each visual layer (see the project brief).
SEMANTIC_LABELS: Dict[str, str] = {
    "syndrome": "Detection events",
    "node_energy": "Feature activity",
    "node_delta_energy": "Feature change",
    "directional_flow": "Directional feature flow",
    "logical_logits": "Logical evidence",
    "logical_probs": "Logical probability",
    "edge_probe_prob": "Diagnostic edge probe",
    "soft_residual_defect_prob": "Residual defects",
    "representative_recovery": "Representative recovery",
    "node_attribution": "Decision attribution",
    "true_error": "True simulated error",
}

# Probe outputs get a specific, honest label.
PROBE_EDGE_LABEL = "probe-estimated representative edge probability"
PROBE_LOGICAL_LABEL = "post-hoc probe logical evidence"

# Labels that must never be attached to hidden activations.
FORBIDDEN_LABELS = (
    "bp message",
    "belief propagation message",
    "llr",
    "log-likelihood ratio",
    "qubit marginal",
    "bitwise marginal",
    "physical error probability",
    "the correction produced by the cnn",
    "cnn correction",
)


def assert_no_forbidden_labels(*texts: str) -> None:
    """Raise ``ValueError`` if any text uses a forbidden physical label.

    Used by tests and exporters to guarantee the viewer never mislabels hidden
    activations as physical quantities.
    """
    for text in texts:
        if text is None:
            continue
        lowered = str(text).lower()
        for bad in FORBIDDEN_LABELS:
            if bad in lowered:
                raise ValueError(
                    f"Forbidden semantic label {bad!r} found in {text!r}. Hidden "
                    "activations are learned features, not physical probabilities."
                )


@dataclass
class LayerTrace:
    layer_index: int
    layer_name: str
    node_energy: Optional[np.ndarray] = None
    node_delta_energy: Optional[np.ndarray] = None
    node_pca3: Optional[np.ndarray] = None
    top_messages: Optional[np.ndarray] = None
    logical_logits: Optional[np.ndarray] = None
    logical_probs: Optional[np.ndarray] = None
    logical_entropy: Optional[float] = None
    logical_margin: Optional[float] = None
    predicted_logical_class: Optional[np.ndarray] = None
    edge_probe_prob: Optional[np.ndarray] = None
    soft_residual_defect_prob: Optional[np.ndarray] = None
    node_attribution: Optional[np.ndarray] = None


@dataclass
class CascadeTrace:
    manifest: dict
    geometry: dict
    sample: dict
    layers: List[LayerTrace] = field(default_factory=list)
