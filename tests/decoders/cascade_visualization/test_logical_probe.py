import numpy as np

from qldpc_bench.decoders.cascade.config import (
    CascadeExperimentConfig,
    CascadeModelConfig,
    NoiseConfig,
)
from qldpc_bench.decoders.cascade.train import train
from qldpc_bench.decoders.cascade_visualization.config import (
    ProbeTrainingConfig,
    VisualizationConfig,
)
from qldpc_bench.decoders.cascade_visualization.probes import LogicalProbe, fit_logical_probes
from qldpc_bench.decoders.cascade_visualization.trace import CascadeTraceExtractor


def _train_tiny(tmp_path, depth=2):
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=1,
            hidden_dim=8,
            depth=depth,
            task_basis="z",
            data_mode="surface_code_capacity",
            conv_kernel_time=1,
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.1),
    )
    cfg.train.total_steps = 3
    cfg.train.batch_size = 16
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True
    cfg.train.warmup_steps = 1
    cfg.train.checkpoint_every = 1000
    cfg.train.output_dir = str(tmp_path / "train")
    return train(cfg)


def _probe_cfg(ckpt, out_path):
    return ProbeTrainingConfig(
        checkpoint_path=ckpt,
        code_id="surface_rotated_d3",
        output_path=str(out_path),
        probe_type="logical",
        num_train_samples=256,
        num_val_samples=64,
        batch_size=64,
        p=0.1,
        selected_layers="blocks",
        probe_model="linear",
        max_steps=60,
        device="cpu",
    )


def test_fit_logical_probe_and_save_load(tmp_path):
    ckpt = _train_tiny(tmp_path)
    out = tmp_path / "probe.pt"
    probe = fit_logical_probes(_probe_cfg(ckpt, out))
    assert out.exists()
    assert set(probe.heads.keys()) == {0, 1, 2}
    assert probe.out_features == 1
    # validation metrics recorded per layer
    for layer in probe.heads:
        assert "val_block_acc" in probe.meta["val_metrics"][layer]

    reloaded = LogicalProbe.load(out)
    assert set(reloaded.heads.keys()) == set(probe.heads.keys())
    assert reloaded.in_features == probe.in_features


def test_probe_attached_produces_posthoc_logical_evidence(tmp_path):
    ckpt = _train_tiny(tmp_path)
    out = tmp_path / "probe.pt"
    fit_logical_probes(_probe_cfg(ckpt, out))

    viz = VisualizationConfig(
        checkpoint_path=ckpt,
        code_id="surface_rotated_d3",
        code_family="surface",
        output_dir=str(tmp_path / "bundle"),
        sample_source="dataset",
        num_samples=3,
        p=0.1,
        logical_evidence_mode="posthoc_logical_probe",
        logical_probe_path=str(out),
        device="cpu",
        save_attribution=False,
        save_edge_probe=False,
        save_representative_recovery=False,
    )
    extractor = CascadeTraceExtractor(viz)
    extractor.attach_logical_probe(LogicalProbe.load(out, extractor))
    traces = extractor.extract()

    assert traces[0].manifest["logical_evidence_label"] == "post-hoc probe logical evidence"
    for layer in traces[0].layers:
        assert layer.logical_probs is not None
        assert layer.logical_probs.shape == (1,)
        assert 0.0 <= float(layer.logical_probs[0]) <= 1.0
