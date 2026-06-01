import json

import numpy as np
import pytest
import torch

pytest.importorskip("stim")

from qldpc_bench.decoders.cascade.config import CascadeExperimentConfig, CascadeModelConfig, NoiseConfig
from qldpc_bench.decoders.cascade.export import export_checkpoint
from qldpc_bench.decoders.cascade.train import train
from qldpc_bench.decoders.cascade.visualize import visualize_checkpoint_sample


def _surface_trace_config(output_dir) -> CascadeExperimentConfig:
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=3,
            hidden_dim=8,
            depth=1,
            task_basis="z",
            data_mode="surface_stim",
        ),
        noise=NoiseConfig(model="circuit_depolarizing", p=0.002),
    )
    cfg.train.total_steps = 1
    cfg.train.batch_size = 2
    cfg.train.output_dir = str(output_dir)
    cfg.train.checkpoint_every = 1000
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True
    cfg.train.warmup_steps = 1
    return cfg


def test_trace_npz_and_torchscript_export_are_loadable(tmp_path):
    cfg = _surface_trace_config(tmp_path / "train")
    checkpoint = train(cfg)

    trace_path = visualize_checkpoint_sample(checkpoint, tmp_path / "trace.npz", p=0.002, device="cpu")
    data = np.load(trace_path, allow_pickle=True)

    assert set(data.files) >= {
        "syndrome",
        "true_observables",
        "predicted_observables",
        "logical_probs_by_layer",
        "logical_logits_by_layer",
        "node_energy_by_layer",
        "node_delta_energy_by_layer",
        "detector_coords",
        "valid_mask",
        "geometry_metadata",
    }
    assert data["logical_probs_by_layer"].shape[0] == cfg.model.depth + 1
    assert data["logical_logits_by_layer"].shape == data["logical_probs_by_layer"].shape
    assert data["node_delta_energy_by_layer"].shape[0] == cfg.model.depth + 1
    metadata = json.loads(str(data["geometry_metadata"]))
    assert metadata["code_family"] == "surface"
    assert metadata["strong_id"]

    exported = export_checkpoint(checkpoint, tmp_path / "model.pt", format="torchscript", device="cpu")
    model = torch.jit.load(str(exported))
    x = torch.from_numpy(data["syndrome"]).float()
    if x.ndim == 5:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    out = model(x)

    assert tuple(out.shape) == tuple(data["predicted_observables"].shape)
