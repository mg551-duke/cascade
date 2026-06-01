from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .compare import load_result_rows


@dataclass(frozen=True)
class PowerLawFit:
    metric: str
    exponent: float
    intercept_log: float
    prefactor: float
    r_squared: float
    points: int
    candidate_rows: int
    p_values: list[float]
    metric_values: list[float]
    code: Optional[str] = None
    experiment: Optional[str] = None
    exponent_std_error: Optional[float] = None
    intercept_std_error: Optional[float] = None
    exponent_interval_95: Optional[tuple[float, float]] = None


def _row_code(row: dict, fallback_experiment: Optional[str] = None) -> str:
    name = str(row.get("experiment") or fallback_experiment or row.get("code") or "")
    if "bb144_gross" in name:
        return "bb144_gross"
    if "bb288_double_gross" in name:
        return "bb288_double_gross"
    if "bb72" in name:
        return "bb72"
    if "surface" in name:
        return "surface"
    return name


def fit_power_law(p_values: Iterable[float], metric_values: Iterable[float], *, metric: str) -> PowerLawFit:
    pairs = [
        (float(p), float(value))
        for p, value in zip(p_values, metric_values)
        if np.isfinite(p) and np.isfinite(value) and p > 0.0 and value > 0.0
    ]
    if len(pairs) < 2:
        raise ValueError("At least two positive finite points are required for a power-law fit")
    pairs.sort(key=lambda item: item[0])
    p = np.asarray([item[0] for item in pairs], dtype=np.float64)
    y = np.asarray([item[1] for item in pairs], dtype=np.float64)
    log_p = np.log(p)
    log_y = np.log(y)
    exponent, intercept = np.polyfit(log_p, log_y, deg=1)
    pred = exponent * log_p + intercept
    residual = float(np.square(log_y - pred).sum())
    total = float(np.square(log_y - log_y.mean()).sum())
    r_squared = 1.0 if total == 0.0 and residual == 0.0 else 1.0 - residual / max(total, np.finfo(float).tiny)
    exponent_std_error: Optional[float] = None
    intercept_std_error: Optional[float] = None
    exponent_interval_95: Optional[tuple[float, float]] = None
    if len(pairs) > 2:
        sxx = float(np.square(log_p - log_p.mean()).sum())
        if sxx > 0.0:
            sigma_squared = residual / (len(pairs) - 2)
            exponent_std_error = float(np.sqrt(sigma_squared / sxx))
            intercept_std_error = float(np.sqrt(sigma_squared * (1.0 / len(pairs) + log_p.mean() ** 2 / sxx)))
            z_95 = 1.959963984540054
            exponent_interval_95 = (
                float(exponent - z_95 * exponent_std_error),
                float(exponent + z_95 * exponent_std_error),
            )
    return PowerLawFit(
        metric=metric,
        exponent=float(exponent),
        intercept_log=float(intercept),
        prefactor=float(np.exp(intercept)),
        r_squared=float(r_squared),
        points=int(len(pairs)),
        candidate_rows=int(len(pairs)),
        p_values=p.tolist(),
        metric_values=y.tolist(),
        exponent_std_error=exponent_std_error,
        intercept_std_error=intercept_std_error,
        exponent_interval_95=exponent_interval_95,
    )


def fit_power_law_from_rows(
    rows: Iterable[dict],
    *,
    metric: str = "p_l_per_cycle",
    code: Optional[str] = None,
    experiment: Optional[str] = None,
    p_min: Optional[float] = None,
    p_max: Optional[float] = None,
) -> PowerLawFit:
    selected = []
    for row in rows:
        if metric not in row or "p" not in row:
            continue
        row_experiment = str(row.get("experiment") or experiment or "")
        if code is not None and _row_code(row, fallback_experiment=experiment) != code:
            continue
        if experiment is not None and row_experiment != experiment:
            continue
        p = float(row["p"])
        if p_min is not None and p < p_min:
            continue
        if p_max is not None and p > p_max:
            continue
        selected.append(row)
    fit = fit_power_law((row["p"] for row in selected), (row[metric] for row in selected), metric=metric)
    return replace(fit, candidate_rows=len(selected), code=code, experiment=experiment)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit a Cascade eval result power law y ~= c*p^m.")
    parser.add_argument("inputs", nargs="+", help="JSONL eval files or JSON summary files.")
    parser.add_argument("--metric", default="p_l_per_cycle")
    parser.add_argument("--code", help="Optional code filter, e.g. surface, bb72, bb144_gross.")
    parser.add_argument(
        "--experiment",
        help="Optional exact experiment-name filter; also used as fallback metadata for raw eval JSONL rows.",
    )
    parser.add_argument("--p-min", type=float)
    parser.add_argument("--p-max", type=float)
    parser.add_argument("--output", help="Optional JSON output path.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict:
    args = parse_args(argv)
    rows = []
    for path in args.inputs:
        rows.extend(load_result_rows(path))
    fit = fit_power_law_from_rows(
        rows,
        metric=args.metric,
        code=args.code,
        experiment=args.experiment,
        p_min=args.p_min,
        p_max=args.p_max,
    )
    out = asdict(fit)
    text = json.dumps(out, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return out


if __name__ == "__main__":  # pragma: no cover
    main()
