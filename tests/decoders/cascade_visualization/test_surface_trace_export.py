from qldpc_bench.decoders.cascade.config import (
    CascadeExperimentConfig,
    CascadeModelConfig,
    NoiseConfig,
)
from qldpc_bench.decoders.cascade.train import train
from qldpc_bench.decoders.cascade_visualization.config import VisualizationConfig
from qldpc_bench.decoders.cascade_visualization.export import export_trace_bundle, load_trace_bundle
from qldpc_bench.decoders.cascade_visualization.trace import CascadeTraceExtractor


def _train_tiny(tmp_path):
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=1,
            hidden_dim=8,
            depth=2,
            task_basis="z",
            data_mode="surface_code_capacity",
            conv_kernel_time=1,
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.08),
    )
    cfg.train.total_steps = 2
    cfg.train.batch_size = 16
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True
    cfg.train.warmup_steps = 1
    cfg.train.checkpoint_every = 1000
    cfg.train.output_dir = str(tmp_path / "train")
    return train(cfg)


def test_surface_code_capacity_trace_export(tmp_path):
    ckpt = _train_tiny(tmp_path)
    viz = VisualizationConfig(
        checkpoint_path=ckpt,
        code_id="surface_rotated_d3",
        code_family="surface",
        output_dir=str(tmp_path / "bundle"),
        sample_source="dataset",
        num_samples=3,
        logical_evidence_mode="final_head_on_each_layer",
        device="cpu",
        save_attribution=False,
        save_edge_probe=False,
        save_representative_recovery=False,
    )
    extractor = CascadeTraceExtractor(viz)
    traces = extractor.extract()
    assert len(traces) == 3
    out = export_trace_bundle(traces, viz.output_dir)

    bundle = load_trace_bundle(out)
    geometry = bundle["geometry"]
    assert geometry["node_count"] == 4  # d=3 rotated surface has 4 X-stabilisers
    assert len(geometry["detector_coords"]) == 4
    assert geometry["surface_metadata"]["layout"] == "planar"
    assert "data_coords" in geometry["surface_metadata"]

    sample = bundle["samples"][0]
    assert sample["syndrome"].shape == (4,)
    assert "final_probs" in sample
    assert sample["node_energy_by_layer"].shape[0] == len(bundle["manifest"]["layer_indices"])
