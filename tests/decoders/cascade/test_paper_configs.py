from pathlib import Path

from qldpc_bench.decoders.cascade.config import load_config


def test_all_yaml_configs_load():
    paths = sorted(Path("configs/cascade").rglob("*.yaml"))
    assert paths
    for path in paths:
        cfg = load_config(path)
        assert cfg.name
        assert cfg.model.hidden_dim > 0
        assert cfg.model.depth > 0


def test_surface_memory_x_configs_cover_standard_smoke_distances():
    expected = {3, 5, 7, 15}
    found = {}
    for path in Path("configs/cascade").glob("surface_rotated_d*_memory_x.yaml"):
        cfg = load_config(path)
        found[cfg.model.distance] = cfg
        assert cfg.model.code_family == "surface"
        assert cfg.model.data_mode == "surface_stim"
        assert cfg.model.task_basis == "x"
        assert cfg.name.endswith("memory_x")
        assert cfg.train.output_dir.endswith("memory_x")

    assert set(found) == expected


def test_paper_reference_configs_load_and_record_scale_metadata():
    paths = sorted(Path("configs/cascade/paper").glob("*.yaml"))
    assert paths

    by_name = {}
    for path in paths:
        cfg = load_config(path)
        by_name[cfg.name] = cfg
        assert cfg.paper.run_scale == "paper_scale"
        assert cfg.paper.source == "arxiv:2604.08358"
        assert cfg.paper.figure
        assert cfg.paper.target_name
        assert cfg.paper.target_metric in {"p_l_per_cycle", "error_suppression_exponent"}
        assert cfg.paper.reported_hardware
        assert cfg.paper.model_size_evidence
        assert cfg.train.total_steps == 80000
        assert cfg.train.batch_size == 3328
        assert cfg.model.parameterization == "mup"
        assert cfg.model.torch_compile is True

    gross = by_name["paper_bb144_gross_circuit_level_l14_h512"]
    assert gross.model.hidden_dim == 512
    assert gross.model.depth == 14
    assert gross.model.rounds == 12
    assert gross.model.bb_readout_scatter == "learned"
    assert gross.train.target_p == 0.0055
    assert 0.001 in gross.eval.p_values
    assert gross.paper.target_threshold == 1e-10

    surface_d19 = by_name["paper_surface_rotated_d19_l19_h128"]
    assert surface_d19.model.distance == 19
    assert surface_d19.model.rounds == 19
    assert surface_d19.model.depth == 19
    assert surface_d19.model.hidden_dim == 128

    scaling = {
        cfg.model.hidden_dim: cfg
        for cfg in by_name.values()
        if cfg.name.startswith("paper_surface_rotated_d15_data_level_l8_h")
    }
    assert set(scaling) == {16, 64, 256}
    for width, cfg in scaling.items():
        assert cfg.model.distance == 15
        assert cfg.model.rounds == 15
        assert cfg.model.depth == 8
        assert cfg.model.hidden_dim == width
        assert cfg.noise.model == "data_depolarizing"
        assert cfg.noise.p == 0.13
        assert cfg.train.target_p == 0.13
        assert cfg.paper.target_metric == "error_suppression_exponent"
