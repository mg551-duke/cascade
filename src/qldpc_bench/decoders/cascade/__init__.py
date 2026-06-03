"""qldpc_bench compatibility shim for the standalone :mod:`cascade` package."""

from importlib import import_module
import sys

_SUBMODULES = [
    "baselines",
    "bb",
    "calibration",
    "compare",
    "config",
    "convs",
    "convs_triton",
    "data",
    "ema",
    "eval",
    "export",
    "geometry",
    "metrics",
    "model",
    "optim",
    "profile",
    "scaling",
    "sinter_adapter",
    "surface",
    "surface_code_capacity",
    "sweep",
    "tensorize",
    "train",
    "visualize",
]

for _name in _SUBMODULES:
    _module = import_module(f"cascade.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module

from cascade.config import CascadeExperimentConfig, CascadeModelConfig, EvalConfig, NoiseConfig, PaperMetadata, TrainConfig
from cascade.model import CascadeNet

__all__ = [
    "CascadeExperimentConfig",
    "CascadeModelConfig",
    "CascadeNet",
    "EvalConfig",
    "NoiseConfig",
    "PaperMetadata",
    "TrainConfig",
]
