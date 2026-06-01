import json

from qldpc_bench.decoders.cascade.compare import (
    PAPER_SURFACE_TARGETS,
    PAPER_TARGETS,
    compare_result_files,
    compare_rows_to_target,
    compare_rows_to_surface_suppression_target,
    main,
)


def test_compare_reports_missing_for_unrelated_smoke_summary(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps([{"experiment": "bb72_code_capacity", "p": 0.001, "shots": 16, "p_l_per_cycle": 0.0}]))

    comparisons = compare_result_files([path])

    assert comparisons
    assert {item.status for item in comparisons} == {"missing"}


def test_compare_detects_paper_target_mismatch_and_inconclusive_match():
    target = next(t for t in PAPER_TARGETS if t.name == "bb144_gross_p001")

    mismatch = compare_rows_to_target(
        [{"experiment": "bb144_gross", "p": 0.001, "shots": 1000, "p_l_per_cycle": 1e-4}],
        target,
    )
    assert mismatch.status == "mismatch"

    inconclusive = compare_rows_to_target(
        [{"experiment": "bb144_gross", "p": 0.001, "shots": 1000, "p_l_per_cycle": 0.0}],
        target,
    )
    assert inconclusive.status == "inconclusive"


def test_compare_requires_interval_upper_bound_below_target_for_match():
    target = next(t for t in PAPER_TARGETS if t.name == "bb144_gross_p001")

    inconclusive = compare_rows_to_target(
        [
            {
                "experiment": "bb144_gross",
                "p": 0.001,
                "shots": target.min_shots_for_claim,
                "p_l_per_cycle": 0.0,
                "p_l_per_cycle_interval": [0.0, target.threshold * 10],
            }
        ],
        target,
    )
    assert inconclusive.status == "inconclusive"
    assert inconclusive.observed_interval == (0.0, target.threshold * 10)
    assert "interval upper bound" in inconclusive.reason

    match = compare_rows_to_target(
        [
            {
                "experiment": "bb144_gross",
                "p": 0.001,
                "shots": target.min_shots_for_claim,
                "p_l_per_cycle": target.threshold / 10,
                "p_l_per_cycle_interval": [0.0, target.threshold / 2],
            }
        ],
        target,
    )
    assert match.status == "match"
    assert match.observed_interval == (0.0, target.threshold / 2)


def test_compare_marks_code_capacity_target_row_as_inconclusive():
    target = next(t for t in PAPER_TARGETS if t.name == "bb288_double_gross_p002")

    result = compare_rows_to_target(
        [{"experiment": "bb288_double_gross_code_capacity", "p": 0.002, "shots": 16, "p_l_per_cycle": 1e-2}],
        target,
    )

    assert result.status == "inconclusive"
    assert "code-capacity" in result.reason


def test_compare_prefers_circuit_level_target_row_over_code_capacity():
    target = next(t for t in PAPER_TARGETS if t.name == "bb144_gross_p001")

    result = compare_rows_to_target(
        [
            {"experiment": "bb144_gross_code_capacity", "p": 0.001, "shots": 1000, "p_l_per_cycle": 0.0},
            {"experiment": "bb144_gross_circuit_level", "p": 0.001, "shots": 16, "p_l_per_cycle": 1e-2},
        ],
        target,
    )

    assert result.status == "mismatch"
    assert result.row["experiment"] == "bb144_gross_circuit_level"


def test_compare_cli_target_selection(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text("[]")

    rows = main([str(path), "--target", "bb144_gross_p001"])

    assert [row["target"] for row in rows] == ["bb144_gross_p001"]


def _surface_row(distance: int, rate: float, *, shots: int = 200_000) -> dict:
    return {
        "experiment": f"surface_rotated_d{distance}",
        "code": f"surface_rotated_d{distance}",
        "code_family": "surface",
        "data_mode": "surface_stim",
        "noise_model": "circuit_depolarizing",
        "distance": distance,
        "p": 0.002,
        "shots": shots,
        "p_l_per_cycle": rate,
    }


def test_surface_suppression_target_mismatch_when_lambda_is_too_small():
    target = PAPER_SURFACE_TARGETS[0]
    rows = [
        _surface_row(7, 1e-3),
        _surface_row(11, 8e-4),
        _surface_row(15, 6e-4),
        _surface_row(19, 5e-4),
    ]

    result = compare_rows_to_surface_suppression_target(rows, target)

    assert result.status == "mismatch"
    assert result.observed is not None
    assert result.observed < target.threshold
    assert result.row["distances"] == [7, 11, 15, 19]


def test_surface_suppression_target_can_match_with_enough_distances_and_shots():
    target = PAPER_SURFACE_TARGETS[0]
    lam = 10.0
    rows = [
        _surface_row(distance, 0.2 * lam ** (-(distance + 1) / 2))
        for distance in (7, 11, 15, 19)
    ]

    result = compare_rows_to_surface_suppression_target(rows, target)

    assert result.status == "match"
    assert result.observed is not None
    assert abs(result.observed - lam) < 1e-9
    assert result.shots == 200_000


def test_surface_suppression_target_requires_multiple_positive_distances():
    target = PAPER_SURFACE_TARGETS[0]
    result = compare_rows_to_surface_suppression_target([_surface_row(7, 0.0)], target)

    assert result.status == "inconclusive"
    assert "could not be fit" in result.reason


def test_surface_suppression_target_parses_legacy_distance_labels():
    target = PAPER_SURFACE_TARGETS[0]
    result = compare_rows_to_surface_suppression_target(
        [
            {"experiment": "surface_d7", "p": 0.002, "shots": 10, "p_l_per_cycle": 1e-3},
            {"experiment": "surface_d11", "p": 0.002, "shots": 10, "p_l_per_cycle": 1e-5},
        ],
        target,
    )

    assert result.status == "inconclusive"
    assert result.observed is not None
    assert result.row["distances"] == [7, 11]
    assert "only 2 distances" in result.reason


def test_default_comparison_includes_surface_suppression_target(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text("[]")

    rows = main([str(path)])

    assert "surface_circuit_lambda_p002" in {row["target"] for row in rows}
