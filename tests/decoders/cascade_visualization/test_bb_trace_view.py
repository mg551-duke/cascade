import numpy as np

from qldpc_bench.decoders.cascade.bb import BBCodeGeometry
from qldpc_bench.decoders.cascade.config import (
    CascadeExperimentConfig,
    CascadeModelConfig,
    NoiseConfig,
)
from qldpc_bench.decoders.cascade.train import train
from qldpc_bench.decoders.cascade_visualization.bb_view import bb_geometry_dict
from qldpc_bench.decoders.cascade_visualization.config import VisualizationConfig
from qldpc_bench.decoders.cascade_visualization.export import export_trace_bundle, load_trace_bundle
from qldpc_bench.decoders.cascade_visualization.trace import CascadeTraceExtractor


def test_bb_geometry_dict_torus_planes():
    g = BBCodeGeometry.from_spec("bb72", rounds=1)
    d = bb_geometry_dict(g)
    bb = d["bb_metadata"]
    assert bb["layout"] == "unwrapped_torus_planes"
    assert bb["torus"] is True
    assert bb["seam_wrap"] == {"ell": 6, "m": 6, "wrap_x": True, "wrap_y": True}
    assert len(d["node_plot_xy"]) == d["node_count"]
    assert len(bb["data_qubit_coords"]) == 72
    assert len(bb["data_plot_xy"]) == 72
    assert np.asarray(bb["logical_x_supports"]).shape == (12, 72)
    # check-to-data and check-to-check structure is present.
    assert len(bb["check_to_data_edges"]) == 12
    assert len(bb["check_to_check_offsets"]) > 0
    # The two check planes occupy disjoint x-panels in the unwrapped layout.
    plot = np.asarray(d["node_plot_xy"])
    planes = np.asarray(d["node_types"])
    assert plot[planes == 0, 0].max() < plot[planes == 1, 0].min()


def _train_tiny_bb(tmp_path):
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="bb",
            distance=6,
            bb_spec="bb72",
            rounds=1,
            hidden_dim=8,
            depth=2,
            task_basis="z",
            data_mode="bb_code_capacity",
            conv_kernel_time=1,
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.05),
    )
    cfg.train.total_steps = 3
    cfg.train.batch_size = 16
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True
    cfg.train.warmup_steps = 1
    cfg.train.checkpoint_every = 1000
    cfg.train.output_dir = str(tmp_path / "train")
    return train(cfg)


def test_bb_trace_extract_and_export(tmp_path):
    ckpt = _train_tiny_bb(tmp_path)
    viz = VisualizationConfig(
        checkpoint_path=ckpt,
        code_id="bb72",
        code_family="bb",
        output_dir=str(tmp_path / "bundle"),
        sample_source="dataset",
        num_samples=3,
        p=0.05,
        logical_evidence_mode="final_head_on_each_layer",
        device="cpu",
        save_attribution=True,
        attribution_method="grad_x_activation",
        save_representative_recovery=True,
        base_recovery_backend="canonical_solver",
        save_edge_probe=False,
        save_directional_flow=True,
    )
    extractor = CascadeTraceExtractor(viz)
    traces = extractor.extract()
    avail = traces[0].manifest["available_fields"]
    assert avail["node_energy"] and avail["logical_probs"] and avail["node_attribution"]
    # Directional flow is a surface-only (Conv3d) feature; BB must not claim it.
    assert avail["top_messages"] is False
    # Representative recovery (BB via GF(2) solver) is valid against H and L.
    assert avail["representative_recovery"] is True

    geom = BBCodeGeometry.from_spec("bb72", rounds=1)
    H, L = geom.hx, geom.logicals.logical_x
    rec = traces[0].sample["representative_recovery_final"]
    syn = traces[0].sample["syndrome"]
    lam = traces[0].sample["observables_pred"]
    assert rec.shape == (72,)
    assert np.array_equal((rec @ H.T) % 2, syn)
    assert np.array_equal((rec @ L.T) % 2, lam)

    node_count = traces[0].geometry["node_count"]
    for layer in traces[0].layers:
        assert layer.node_energy.shape == (node_count,)
        assert layer.node_attribution.shape == (node_count,)

    out = export_trace_bundle(traces, tmp_path / "bundle")
    bundle = load_trace_bundle(out)
    assert bundle["geometry"]["bb_metadata"]["layout"] == "unwrapped_torus_planes"
    assert "node_energy_by_layer" in bundle["samples"][0]
