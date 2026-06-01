from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np


def block_failure_rate(predicted: np.ndarray, actual: np.ndarray) -> tuple[float, int]:
    predicted = np.asarray(predicted, dtype=np.bool_)
    actual = np.asarray(actual, dtype=np.bool_)
    mismatch = predicted != actual
    block_errors = mismatch.any(axis=1)
    return float(block_errors.mean()) if block_errors.size else 0.0, int(block_errors.sum())


def per_observable_errors(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    predicted = np.asarray(predicted, dtype=np.bool_)
    actual = np.asarray(actual, dtype=np.bool_)
    return (predicted != actual).sum(axis=0).astype(np.int64)


def logical_error_per_cycle(p_block: float, k: int, rounds: int) -> float:
    p_block = float(np.clip(p_block, 0.0, 1.0))
    if k <= 0 or rounds <= 0:
        raise ValueError("k and rounds must be positive")
    inside = 2.0 * (1.0 - p_block) ** (1.0 / k) - 1.0
    inside = float(np.clip(inside, -1.0, 1.0))
    return float((1.0 - np.sign(inside) * (abs(inside) ** (1.0 / rounds))) / 2.0)


def wilson_interval(errors: int, shots: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if shots <= 0:
        return 0.0, 1.0
    phat = errors / shots
    denom = 1.0 + z * z / shots
    center = (phat + z * z / (2 * shots)) / denom
    margin = z * np.sqrt((phat * (1.0 - phat) + z * z / (4 * shots)) / shots) / denom
    return float(max(0.0, center - margin)), float(min(1.0, center + margin))


@dataclass(frozen=True)
class ConfidenceSummary:
    discard_fraction: float
    accepted: int
    discarded: int
    acceptance_fraction: float
    block_errors: int
    p_block: float
    p_l_per_cycle: float
    p_block_interval: tuple[float, float]
    p_l_per_cycle_interval: tuple[float, float]


def confidence_scores(logits: np.ndarray, mode: Literal["product", "minimum"] = "minimum") -> np.ndarray:
    probs = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    per_obs = np.maximum(probs, 1.0 - probs)
    if mode == "product":
        return per_obs.prod(axis=1)
    if mode == "minimum":
        return per_obs.min(axis=1)
    raise ValueError(f"Unknown confidence mode {mode!r}")


def postselection_curve(
    logits: np.ndarray,
    predicted: np.ndarray,
    actual: np.ndarray,
    discard_fractions: Iterable[float],
    mode: Literal["product", "minimum"] = "minimum",
    *,
    k: int | None = None,
    rounds: int = 1,
) -> list[ConfidenceSummary]:
    conf = confidence_scores(logits, mode=mode)
    actual_bool = np.asarray(actual, dtype=np.bool_)
    k = actual_bool.shape[1] if k is None else int(k)
    block_errors = (np.asarray(predicted, dtype=np.bool_) != actual_bool).any(axis=1)
    order = np.argsort(-conf)
    out: list[ConfidenceSummary] = []
    shots = len(conf)
    for frac in discard_fractions:
        frac = float(frac)
        keep = max(0, min(shots, int(round(shots * (1.0 - frac)))))
        discarded = shots - keep
        idx = order[:keep]
        errors = int(block_errors[idx].sum()) if keep else 0
        rate = errors / keep if keep else 0.0
        block_interval = wilson_interval(errors, keep)
        out.append(
            ConfidenceSummary(
                discard_fraction=frac,
                accepted=keep,
                discarded=discarded,
                acceptance_fraction=keep / shots if shots else 0.0,
                block_errors=errors,
                p_block=rate,
                p_l_per_cycle=logical_error_per_cycle(rate, k, rounds),
                p_block_interval=block_interval,
                p_l_per_cycle_interval=(
                    logical_error_per_cycle(block_interval[0], k, rounds),
                    logical_error_per_cycle(block_interval[1], k, rounds),
                ),
            )
        )
    return out


def reliability_bins(logits: np.ndarray, actual: np.ndarray, num_bins: int = 15) -> list[dict]:
    probs = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    actual = np.asarray(actual, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    bins = []
    flat_p = probs.reshape(-1)
    flat_y = actual.reshape(-1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (flat_p >= lo) & (flat_p <= hi)
        else:
            mask = (flat_p >= lo) & (flat_p < hi)
        count = int(mask.sum())
        bins.append(
            {
                "bin_start": float(lo),
                "bin_end": float(hi),
                "count": count,
                "predicted_flip_probability": float(flat_p[mask].mean()) if count else 0.0,
                "empirical_flip_rate": float(flat_y[mask].mean()) if count else 0.0,
            }
        )
    return bins


def aggregate_counts(logits: np.ndarray, actual: np.ndarray, rounds: int, confidence_discard_rates: Iterable[float]) -> dict:
    return aggregate_counts_with_confidence_mode(logits, actual, rounds, confidence_discard_rates, "minimum")


def aggregate_counts_with_confidence_mode(
    logits: np.ndarray,
    actual: np.ndarray,
    rounds: int,
    confidence_discard_rates: Iterable[float],
    confidence_mode: Literal["product", "minimum"] = "minimum",
) -> dict:
    predicted = np.asarray(logits) > 0
    actual_bool = np.asarray(actual, dtype=np.bool_)
    p_block, block_errors = block_failure_rate(predicted, actual_bool)
    per_obs = per_observable_errors(predicted, actual_bool)
    shots = int(actual_bool.shape[0])
    num_observables = int(actual_bool.shape[1])
    per_obs_predicted_positive = predicted.sum(axis=0).astype(np.int64)
    per_obs_actual_positive = actual_bool.sum(axis=0).astype(np.int64)
    per_obs_rate = per_obs / max(1, shots)
    per_obs_intervals = [wilson_interval(int(errors), shots) for errors in per_obs]
    no_flip_predicted = np.zeros_like(actual_bool, dtype=np.bool_)
    no_flip_p_block, no_flip_block_errors = block_failure_rate(no_flip_predicted, actual_bool)
    p_block_interval = wilson_interval(block_errors, shots)
    no_flip_p_block_interval = wilson_interval(no_flip_block_errors, shots)
    return {
        "shots": shots,
        "block_errors": int(block_errors),
        "p_block": float(p_block),
        "p_l_per_cycle": logical_error_per_cycle(p_block, num_observables, rounds),
        "p_block_interval": p_block_interval,
        "p_l_per_cycle_interval": (
            logical_error_per_cycle(p_block_interval[0], num_observables, rounds),
            logical_error_per_cycle(p_block_interval[1], num_observables, rounds),
        ),
        "no_flip_block_errors": int(no_flip_block_errors),
        "no_flip_p_block": float(no_flip_p_block),
        "no_flip_p_l_per_cycle": logical_error_per_cycle(no_flip_p_block, num_observables, rounds),
        "no_flip_p_block_interval": no_flip_p_block_interval,
        "no_flip_p_l_per_cycle_interval": (
            logical_error_per_cycle(no_flip_p_block_interval[0], num_observables, rounds),
            logical_error_per_cycle(no_flip_p_block_interval[1], num_observables, rounds),
        ),
        "per_observable_errors": per_obs.tolist(),
        "per_observable_error_rate": per_obs_rate.astype(float).tolist(),
        "per_observable_error_interval": per_obs_intervals,
        "predicted_positive": int(predicted.sum()),
        "actual_positive": int(actual_bool.sum()),
        "per_observable_predicted_positive": per_obs_predicted_positive.tolist(),
        "per_observable_actual_positive": per_obs_actual_positive.tolist(),
        "confidence_mode": confidence_mode,
        "confidence": [
            s.__dict__
            for s in postselection_curve(
                logits,
                predicted,
                actual_bool,
                confidence_discard_rates,
                mode=confidence_mode,
                k=num_observables,
                rounds=rounds,
            )
        ],
        "reliability_bins": reliability_bins(logits, actual_bool),
    }
