import numpy as np

from qldpc_bench.decoders.cascade.metrics import (
    aggregate_counts_with_confidence_mode,
    block_failure_rate,
    logical_error_per_cycle,
    postselection_curve,
    reliability_bins,
    wilson_interval,
)


def test_metrics_block_pl_and_intervals():
    predicted = np.array([[0, 0], [1, 0], [1, 1]], dtype=bool)
    actual = np.array([[0, 0], [0, 0], [1, 0]], dtype=bool)
    p_block, errors = block_failure_rate(predicted, actual)
    assert errors == 2
    assert np.isclose(p_block, 2 / 3)
    assert logical_error_per_cycle(0.0, k=2, rounds=3) == 0.0
    lo, hi = wilson_interval(2, 3)
    assert 0 <= lo <= hi <= 1


def test_confidence_and_reliability_bins():
    logits = np.array([[5.0, -5.0], [0.1, -0.1], [-3.0, 3.0]])
    actual = np.array([[1, 0], [1, 0], [0, 1]], dtype=bool)
    pred = logits > 0
    curve = postselection_curve(logits, pred, actual, [0.0, 1 / 3], mode="minimum")
    assert curve[0].accepted == 3
    assert curve[0].discarded == 0
    assert curve[0].acceptance_fraction == 1.0
    assert curve[0].p_l_per_cycle == 0.0
    assert curve[1].accepted == 2
    assert curve[1].discarded == 1
    assert np.isclose(curve[1].acceptance_fraction, 2 / 3)
    assert curve[1].p_block_interval[0] <= curve[1].p_block <= curve[1].p_block_interval[1]
    assert curve[1].p_l_per_cycle_interval[0] <= curve[1].p_l_per_cycle <= curve[1].p_l_per_cycle_interval[1]
    bins = reliability_bins(logits, actual, num_bins=4)
    assert sum(b["count"] for b in bins) == actual.size


def test_aggregate_counts_respects_confidence_mode():
    probabilities = np.array([[0.99, 0.60], [0.80, 0.80], [0.70, 0.70]])
    logits = np.log(probabilities / (1.0 - probabilities))
    actual = np.array([[0, 1], [1, 1], [1, 1]], dtype=bool)

    product = aggregate_counts_with_confidence_mode(logits, actual, 1, [1 / 3], "product")
    minimum = aggregate_counts_with_confidence_mode(logits, actual, 1, [1 / 3], "minimum")

    assert product["confidence_mode"] == "product"
    assert minimum["confidence_mode"] == "minimum"
    assert product["confidence"][0]["block_errors"] == 1
    assert product["confidence"][0]["accepted"] == 2
    assert product["confidence"][0]["discarded"] == 1
    assert product["confidence"][0]["acceptance_fraction"] == 2 / 3
    assert product["confidence"][0]["p_l_per_cycle"] == logical_error_per_cycle(0.5, k=2, rounds=1)
    assert minimum["confidence"][0]["block_errors"] == 0
    assert minimum["confidence"][0]["p_l_per_cycle"] == 0.0
    assert product["no_flip_block_errors"] == 3
    assert product["no_flip_p_block"] == 1.0
    assert product["no_flip_p_l_per_cycle"] == logical_error_per_cycle(1.0, k=2, rounds=1)
    assert product["p_l_per_cycle_interval"][0] <= product["p_l_per_cycle"] <= product["p_l_per_cycle_interval"][1]
    assert product["no_flip_p_l_per_cycle_interval"][0] <= product["no_flip_p_l_per_cycle"]
    assert product["predicted_positive"] == 6
    assert product["actual_positive"] == 5
    assert product["per_observable_errors"] == [1, 0]
    assert product["per_observable_error_rate"] == [1 / 3, 0.0]
    assert len(product["per_observable_error_interval"]) == 2
    assert product["per_observable_predicted_positive"] == [3, 3]
    assert product["per_observable_actual_positive"] == [2, 3]
