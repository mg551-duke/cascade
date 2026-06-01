import json

import numpy as np

from qldpc_bench.decoders.cascade.scaling import fit_power_law, fit_power_law_from_rows, main


def test_fit_power_law_recovers_exponent():
    p_values = np.array([0.001, 0.002, 0.004, 0.008])
    metric_values = 3.0 * p_values**2.5

    fit = fit_power_law(p_values, metric_values, metric="p_l_per_cycle")

    assert np.isclose(fit.exponent, 2.5)
    assert np.isclose(fit.prefactor, 3.0)
    assert fit.points == 4
    assert fit.r_squared > 0.999999
    assert fit.exponent_std_error is not None
    assert fit.exponent_std_error < 1e-12
    assert fit.exponent_interval_95 is not None
    assert np.allclose(fit.exponent_interval_95, (2.5, 2.5))


def test_fit_power_law_reports_exponent_uncertainty_for_noisy_points():
    p_values = np.array([0.001, 0.002, 0.004, 0.008])
    metric_values = 3.0 * p_values**2.5 * np.array([1.0, 1.1, 0.9, 1.05])

    fit = fit_power_law(p_values, metric_values, metric="p_l_per_cycle")

    assert fit.exponent_std_error is not None
    assert fit.exponent_std_error > 0.0
    assert fit.intercept_std_error is not None
    assert fit.intercept_std_error > 0.0
    assert fit.exponent_interval_95 is not None
    lo, hi = fit.exponent_interval_95
    assert lo < fit.exponent < hi


def test_fit_power_law_from_rows_filters_code_experiment_and_nonpositive_values():
    rows = [
        {"experiment": "surface_data_scaling", "code": "surface", "p": 0.001, "p_l_per_cycle": 0.0},
        {"experiment": "surface_data_scaling", "code": "surface", "p": 0.002, "p_l_per_cycle": 4e-6},
        {"experiment": "surface_data_scaling", "code": "surface", "p": 0.004, "p_l_per_cycle": 1.6e-5},
        {"experiment": "bb72_code_capacity", "p": 0.004, "p_l_per_cycle": 1.0},
    ]

    fit = fit_power_law_from_rows(
        rows,
        code="surface",
        experiment="surface_data_scaling",
    )

    assert np.isclose(fit.exponent, 2.0)
    assert fit.candidate_rows == 3
    assert fit.points == 2
    assert fit.code == "surface"
    assert fit.experiment == "surface_data_scaling"
    assert fit.exponent_interval_95 is None


def test_scaling_cli_writes_json(tmp_path):
    path = tmp_path / "eval.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"experiment": "surface_data_scaling", "p": 0.001, "p_l_per_cycle": 1e-6}),
                json.dumps({"experiment": "surface_data_scaling", "p": 0.002, "p_l_per_cycle": 8e-6}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "fit.json"

    result = main([str(path), "--code", "surface", "--output", str(out)])

    assert np.isclose(result["exponent"], 3.0)
    assert json.loads(out.read_text(encoding="utf-8"))["points"] == 2
    assert json.loads(out.read_text(encoding="utf-8"))["exponent_interval_95"] is None
