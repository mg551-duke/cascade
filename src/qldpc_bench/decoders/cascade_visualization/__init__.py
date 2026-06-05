"""qldpc_bench compatibility shim for :mod:`cascade.visualization`.

Mirrors the ``cascade`` <-> ``qldpc_bench.decoders.cascade`` convention so the
visualization modules import under either name.
"""

from importlib import import_module
import sys

_SUBMODULES = [
    "config",
    "schema",
    "metrics",
    "hooks",
    "directional_flow",
    "trace",
    "probes",
    "attribution",
    "edge_probe",
    "representative_recovery",
    "surface_view",
    "bb_view",
    "export",
    "render_static",
    "viewer_manifest",
    "belief_site",
    "cli",
]

for _name in _SUBMODULES:
    try:
        _module = import_module(f"cascade.visualization.{_name}")
    except ModuleNotFoundError:
        continue
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module

from cascade.visualization import (  # noqa: E402
    ARTIFACT_TYPE,
    SCHEMA_VERSION,
    SEMANTIC_LABELS,
    SEMANTIC_WARNINGS,
    CascadeTrace,
    LayerTrace,
    ProbeTrainingConfig,
    VisualizationConfig,
    assert_no_forbidden_labels,
    build_viewer_manifest,
    write_relay_json_bundle,
)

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
