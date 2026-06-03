import numpy as np

from qldpc_bench.decoders.cascade.config import (
    CascadeExperimentConfig,
    CascadeModelConfig,
    NoiseConfig,
)
from qldpc_bench.decoders.cascade.surface_code_capacity import RotatedSurfaceCode
from qldpc_bench.decoders.cascade.train import train
from qldpc_bench.decoders.cascade_visualization.config import (
    ProbeTrainingConfig,
    VisualizationConfig,
)
from qldpc_bench.decoders.cascade_visualization.edge_probe import (
    EdgeProbe,
    build_incidence,
    fit_edge_probes,
    soft_check_defect,
)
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


def test_soft_check_defect_matches_exact_parity_probability():
    # Single check over 3 edges; compare closed form to brute-force enumeration.
    H = np.array([[1, 1, 1]], dtype=np.uint8)
    p = np.array([[0.1, 0.2, 0.3]])
    q = soft_check_defect(p, H)[0, 0]
    # P(odd number of 1s) by enumeration.
    probs = p[0]
    expect = 0.0
    for bits in range(8):
        b = [(bits >> k) & 1 for k in range(3)]
        pr = np.prod([probs[k] if b[k] else 1 - probs[k] for k in range(3)])
        if sum(b) % 2 == 1:
            expect += pr
    assert abs(q - expect) < 1e-9


def test_build_incidence_rows_sum_to_one_on_support():
    code = RotatedSurfaceCode.build(3)
    H = code.check_matrix("z")
    inc = build_incidence(H)
    assert inc.shape == (H.shape[1], H.shape[0])
    deg = (H.sum(axis=0) > 0)
    sums = inc.sum(axis=1)
    assert np.allclose(sums[deg], 1.0)


def test_fit_edge_probe_and_trace_fields(tmp_path):
    ckpt = _train_tiny(tmp_path)
    out = tmp_path / "edge.pt"
    cfg = ProbeTrainingConfig(
        checkpoint_path=ckpt,
        code_id="surface_rotated_d3",
        output_path=str(out),
        probe_type="edge",
        num_train_samples=256,
        num_val_samples=64,
        batch_size=64,
        p=0.1,
        selected_layers="blocks",
        max_steps=60,
        device="cpu",
        edge_target="true_error",
    )
    probe = fit_edge_probes(cfg)
    assert out.exists()
    assert set(probe.heads.keys()) == {0, 1, 2}
    reloaded = EdgeProbe.load(out)
    assert reloaded.num_data == probe.num_data

    viz = VisualizationConfig(
        checkpoint_path=ckpt,
        code_id="surface_rotated_d3",
        code_family="surface",
        output_dir=str(tmp_path / "bundle"),
        sample_source="dataset",
        num_samples=3,
        p=0.1,
        logical_evidence_mode="final_head_on_each_layer",
        device="cpu",
        save_edge_probe=True,
        edge_probe_path=str(out),
        save_soft_residual_defects=True,
        save_attribution=False,
        save_representative_recovery=False,
        save_directional_flow=False,
    )
    traces = CascadeTraceExtractor(viz).extract()
    assert traces[0].manifest["available_fields"]["edge_probe_prob"] is True
    assert traces[0].manifest["available_fields"]["soft_residual_defect_prob"] is True
    for layer in traces[0].layers:
        assert layer.edge_probe_prob is not None
        assert layer.edge_probe_prob.shape == (probe.num_data,)
        assert np.all((layer.edge_probe_prob >= 0) & (layer.edge_probe_prob <= 1))
        assert layer.soft_residual_defect_prob is not None


def test_attribution_grad_x_activation_and_ig(tmp_path):
    ckpt = _train_tiny(tmp_path)
    for method in ("grad_x_activation", "integrated_gradients"):
        viz = VisualizationConfig(
            checkpoint_path=ckpt,
            code_id="surface_rotated_d3",
            code_family="surface",
            output_dir=str(tmp_path / f"bundle_{method}"),
            sample_source="dataset",
            num_samples=3,
            p=0.1,
            logical_evidence_mode="final_only",
            device="cpu",
            save_attribution=True,
            attribution_method=method,
            integrated_gradients_steps=4,
            save_edge_probe=False,
            save_representative_recovery=False,
            save_directional_flow=False,
        )
        traces = CascadeTraceExtractor(viz).extract()
        assert traces[0].manifest["available_fields"]["node_attribution"] is True
        node_count = traces[0].geometry["node_count"]
        for layer in traces[0].layers:
            assert layer.node_attribution is not None
            assert layer.node_attribution.shape == (node_count,)
            assert np.isfinite(layer.node_attribution).all()
