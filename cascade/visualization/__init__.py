"""Cascade decoder visualization stack.

Faithful, semantically-honest visualization of how a trained Cascade decoder
turns local syndrome *detection events* into a global *logical decision*.

Critical interpretation rule
----------------------------
Cascade hidden features are learned representations. They are **not** BP
messages, **not** LLRs, and **not** bitwise marginals. Internal activations are
never labelled as physical error probabilities unless they come from an
explicitly trained diagnostic probe. The native decoder output is predicted
logical observable flips:

    syndrome / detector bits  ->  predicted logical observable flips

A displayed correction chain, when available, is only a *representative
recovery* derived from a base recovery plus the predicted logical class:

    r_vis(s) = r_base(s) XOR L(lambda_hat)

The canonical implementation lives in :mod:`cascade.visualization`; a
compatibility shim re-exports it as
``qldpc_bench.decoders.cascade_visualization``.
"""

from __future__ import annotations

from .config import ProbeTrainingConfig, VisualizationConfig
from .schema import (
    ARTIFACT_TYPE,
    SCHEMA_VERSION,
    SEMANTIC_LABELS,
    SEMANTIC_WARNINGS,
    CascadeTrace,
    LayerTrace,
    assert_no_forbidden_labels,
)
from .viewer_manifest import build_viewer_manifest, write_relay_json_bundle

__all__ = [
    "VisualizationConfig",
    "ProbeTrainingConfig",
    "CascadeTrace",
    "LayerTrace",
    "ARTIFACT_TYPE",
    "SCHEMA_VERSION",
    "SEMANTIC_LABELS",
    "SEMANTIC_WARNINGS",
    "assert_no_forbidden_labels",
    "build_viewer_manifest",
    "write_relay_json_bundle",
]
