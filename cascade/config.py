from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Literal, Optional

try:
    import yaml
except Exception:  # pragma: no cover - exercised only when optional deps are absent
    yaml = None


CodeFamily = Literal["surface", "bb"]
ReadoutMode = Literal["logical_support_pool", "global_pool_debug"]
NoiseModel = Literal["circuit_depolarizing", "data_depolarizing"]
InputEmbeddingMode = Literal["binary_embedding", "linear_projection"]
BBConvolutionMode = Literal["factorized", "direct"]
BBConvolutionBackend = Literal["torch", "triton_auto", "triton"]
BBReadoutScatterMode = Literal["fixed", "learned"]
ParameterizationMode = Literal["standard", "mup"]


@dataclass
class CascadeModelConfig:
    code_family: CodeFamily
    distance: Optional[int]
    rounds: int
    hidden_dim: int = 64
    depth: int = 8
    bottleneck_factor: int = 4
    conv_kernel_time: int = 3
    conv_kernel_space: int = 3
    residual_scale: str = "paper"
    readout: ReadoutMode = "logical_support_pool"
    use_depthwise_spatial: bool = False
    return_trace: bool = False
    input_channels: int = 2
    input_embedding: InputEmbeddingMode = "binary_embedding"
    bb_convolution: BBConvolutionMode = "factorized"
    bb_conv_backend: BBConvolutionBackend = "torch"
    bb_readout_scatter: BBReadoutScatterMode = "fixed"
    num_observables: Optional[int] = None
    task_basis: Literal["x", "z"] = "z"
    bb_spec: Optional[str] = None
    data_mode: Literal[
        "surface_stim", "surface_code_capacity", "bb_code_capacity", "bb_circuit_level"
    ] = "surface_stim"
    torch_compile: bool = False
    grad_checkpoint: bool = False
    parameterization: ParameterizationMode = "standard"
    mup_base_width: int = 64
    mup_readout_zero_init: bool = True


@dataclass
class NoiseConfig:
    model: NoiseModel = "circuit_depolarizing"
    p: float = 0.007
    after_clifford_depolarization: Optional[float] = None
    before_round_data_depolarization: Optional[float] = None
    before_measure_flip_probability: Optional[float] = None
    after_reset_flip_probability: Optional[float] = None

    def stim_kwargs(self, p: Optional[float] = None) -> Dict[str, float]:
        value = self.p if p is None else p
        if self.model == "circuit_depolarizing":
            defaults = {
                "after_clifford_depolarization": value,
                "before_round_data_depolarization": value,
                "before_measure_flip_probability": value,
                "after_reset_flip_probability": value,
            }
        elif self.model == "data_depolarizing":
            defaults = {
                "after_clifford_depolarization": 0.0,
                "before_round_data_depolarization": value,
                "before_measure_flip_probability": 0.0,
                "after_reset_flip_probability": 0.0,
            }
        else:
            raise ValueError(f"Unsupported noise model {self.model!r}")
        return {
            "after_clifford_depolarization": self.after_clifford_depolarization
            if self.after_clifford_depolarization is not None
            else defaults["after_clifford_depolarization"],
            "before_round_data_depolarization": self.before_round_data_depolarization
            if self.before_round_data_depolarization is not None
            else defaults["before_round_data_depolarization"],
            "before_measure_flip_probability": self.before_measure_flip_probability
            if self.before_measure_flip_probability is not None
            else defaults["before_measure_flip_probability"],
            "after_reset_flip_probability": self.after_reset_flip_probability
            if self.after_reset_flip_probability is not None
            else defaults["after_reset_flip_probability"],
        }


@dataclass
class TrainConfig:
    target_p: float = 0.007
    bootstrap_p: float = 0.002
    bootstrap_steps: int = 400
    anneal_steps: int = 1200
    total_steps: int = 80000
    batch_size: int = 3328
    grad_accum_steps: int = 1
    lr_muon: float = 3e-3
    lr_lion: float = 2e-4
    weight_decay: float = 3e-3
    warmup_steps: int = 1000
    cosine_steps: int = 50000
    final_lr_fraction: float = 0.1
    ema_decay: float = 0.9998
    grad_clip_norm: float = 1.0
    dtype: str = "bf16"
    seed: int = 1
    num_data_workers: int = 0
    checkpoint_every: int = 1000
    log_every: int = 20
    output_dir: str = "runs/cascade"
    device: str = "auto"
    use_adamw_fallback: bool = False


@dataclass
class EvalConfig:
    p_values: list[float] = field(default_factory=lambda: [0.007])
    max_shots: int = 100000
    max_errors: int = 1000
    batch_size: int = 4096
    confidence_discard_rates: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.25, 0.5])
    confidence_mode: Literal["product", "minimum"] = "minimum"
    output_path: str = "cascade_eval.jsonl"


@dataclass
class PaperMetadata:
    run_scale: Literal["unknown", "smoke", "paper_scale"] = "unknown"
    source: str = "arxiv:2604.08358"
    figure: Optional[str] = None
    target_name: Optional[str] = None
    target_metric: Optional[str] = None
    target_p: Optional[float] = None
    target_threshold: Optional[float] = None
    reported_hardware: Optional[str] = None
    model_size_evidence: Optional[str] = None
    notes: Optional[str] = None


@dataclass
class CascadeExperimentConfig:
    model: CascadeModelConfig
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    paper: PaperMetadata = field(default_factory=PaperMetadata)
    name: str = "cascade"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _coerce_dataclass(cls: type, values: Optional[Dict[str, Any]]) -> Any:
    values = dict(values or {})
    valid = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - valid)
    if unknown:
        raise ValueError(f"Unknown fields for {cls.__name__}: {unknown}")
    return cls(**values)


def config_from_dict(values: Dict[str, Any]) -> CascadeExperimentConfig:
    values = dict(values)
    model = _coerce_dataclass(CascadeModelConfig, values.pop("model", {}))
    noise = _coerce_dataclass(NoiseConfig, values.pop("noise", {}))
    train = _coerce_dataclass(TrainConfig, values.pop("train", {}))
    eval_cfg = _coerce_dataclass(EvalConfig, values.pop("eval", {}))
    paper = _coerce_dataclass(PaperMetadata, values.pop("paper", {}))
    name = values.pop("name", "cascade")
    if values:
        raise ValueError(f"Unknown top-level config fields: {sorted(values)}")
    return CascadeExperimentConfig(model=model, noise=noise, train=train, eval=eval_cfg, paper=paper, name=name)


def load_config(path: str | Path) -> CascadeExperimentConfig:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load Cascade YAML configs.")
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return config_from_dict(data)


def save_config(config: CascadeExperimentConfig, path: str | Path) -> None:
    if yaml is None:
        raise RuntimeError("PyYAML is required to save Cascade YAML configs.")
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False)


def update_dataclass(instance: Any, **overrides: Any) -> Any:
    if not is_dataclass(instance):
        raise TypeError("update_dataclass expects a dataclass instance")
    valid = {f.name for f in fields(instance)}
    for key, value in overrides.items():
        if value is not None:
            if key not in valid:
                raise ValueError(f"Unknown field {key!r} for {type(instance).__name__}")
            setattr(instance, key, value)
    return instance


def curriculum_p(train: TrainConfig, step: int) -> float:
    if step < train.bootstrap_steps:
        return train.bootstrap_p
    anneal_start = train.bootstrap_steps
    anneal_end = train.bootstrap_steps + train.anneal_steps
    if step < anneal_end and train.anneal_steps > 0:
        frac = (step - anneal_start + 1) / train.anneal_steps
        return train.bootstrap_p + frac * (train.target_p - train.bootstrap_p)
    return train.target_p


def scaled_curriculum_steps(
    bootstrap_steps: int,
    anneal_steps: int,
    old_total_steps: int,
    new_total_steps: int,
) -> tuple[int, int]:
    if old_total_steps <= 0 or new_total_steps <= 0:
        return bootstrap_steps, anneal_steps

    def scale(value: int) -> int:
        if value <= 0:
            return 0
        return max(1, int(round(value * new_total_steps / old_total_steps)))

    bootstrap = scale(bootstrap_steps)
    anneal = scale(anneal_steps)
    while bootstrap + anneal > new_total_steps:
        if anneal >= bootstrap and anneal > 0:
            anneal -= 1
        elif bootstrap > 0:
            bootstrap -= 1
        else:
            break
    return bootstrap, anneal


def merge_p_values(existing: Iterable[float], override: Optional[str]) -> list[float]:
    if not override:
        return list(existing)
    return [float(x.strip()) for x in override.split(",") if x.strip()]
