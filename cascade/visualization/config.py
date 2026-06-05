"""Configuration dataclasses for Cascade visualization and probe training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional


@dataclass
class VisualizationConfig:
    checkpoint_path: str
    code_id: str
    code_family: Literal["surface", "bb", "generic"]
    output_dir: str

    # Sample source
    sample_source: Literal["stim", "npz", "dataset", "manual"] = "dataset"
    sample_path: Optional[str] = None
    p: Optional[float] = None
    num_samples: int = 8
    seed: int = 0
    # Error channel for code-capacity sampling. "bitflip" is the native
    # single-basis channel the decoder is trained on; "depolarizing" samples
    # correlated X/Y/Z Paulis and feeds the basis-detectable component to the
    # decoder while recording the full Pauli type per qubit (for XYZ overlays).
    noise_channel: Literal["bitflip", "depolarizing"] = "bitflip"

    # Trace extraction
    layer_selection: Literal["all", "blocks", "every_n", "custom"] = "blocks"
    every_n: int = 1
    custom_layers: Optional[List[int]] = None
    save_hidden_raw: bool = False
    save_node_energy: bool = True
    save_node_delta_energy: bool = True
    save_node_pca3: bool = True
    save_directional_flow: bool = True
    save_topk_messages: int = 512

    # Logical evidence
    logical_evidence_mode: Literal[
        "final_head_on_each_layer",
        "posthoc_logical_probe",
        "native_auxiliary_heads",
        "final_only",
    ] = "posthoc_logical_probe"
    logical_probe_path: Optional[str] = None

    # Edge / correction diagnostics
    save_representative_recovery: bool = True
    base_recovery_backend: Literal[
        "repo_baseline", "pymatching", "canonical_solver", "none"
    ] = "repo_baseline"
    edge_probe_path: Optional[str] = None
    save_edge_probe: bool = True
    save_soft_residual_defects: bool = True

    # Attribution
    save_attribution: bool = True
    attribution_method: Literal["grad_x_activation", "integrated_gradients", "none"] = "grad_x_activation"
    attribution_target: Literal["predicted", "true", "observable_index"] = "predicted"
    attribution_observable_index: Optional[int] = None
    integrated_gradients_steps: int = 16

    # Export format
    export_format: Literal["npz", "zarr", "json_npz_bundle"] = "json_npz_bundle"
    float_dtype: Literal["float16", "float32"] = "float16"

    # Rendering
    render_static_png: bool = True
    render_html: bool = True
    max_points_static: int = 20000

    # Inference
    device: str = "auto"
    use_ema: bool = True


@dataclass
class ProbeTrainingConfig:
    checkpoint_path: str
    code_id: str
    output_path: str
    probe_type: Literal["logical", "edge"]
    sample_source: Literal["stim", "dataset", "npz"] = "dataset"
    num_train_samples: int = 50000
    num_val_samples: int = 5000
    batch_size: int = 1024
    p: float = 0.05
    seed: int = 0
    selected_layers: object = "blocks"  # list[int] | Literal["blocks", "all"]
    probe_model: Literal["linear", "two_layer_mlp"] = "linear"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_steps: int = 5000
    early_stop_patience: int = 10
    device: str = "auto"
    use_ema: bool = True
    # Edge-probe target construction (ignored for logical probes).
    edge_target: Literal["true_error", "representative_recovery"] = "representative_recovery"
    base_recovery_backend: Literal[
        "repo_baseline", "pymatching", "canonical_solver", "none"
    ] = "repo_baseline"
