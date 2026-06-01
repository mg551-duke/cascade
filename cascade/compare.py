from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from math import exp, isfinite, log
from pathlib import Path
from typing import Iterable, Literal, Optional


ComparisonStatus = Literal["match", "mismatch", "missing", "inconclusive"]


@dataclass(frozen=True)
class PaperTarget:
    name: str
    code: str
    p: float
    metric: str
    threshold: float
    direction: Literal["<="] = "<="
    min_shots_for_claim: int = 100_000
    requires_circuit_level: bool = True
    source: str = ""
    note: str = ""


@dataclass(frozen=True)
class SurfaceSuppressionTarget:
    name: str
    p: float
    metric: str
    threshold: float
    min_distances_for_claim: int = 4
    min_shots_per_distance: int = 100_000
    source: str = ""
    note: str = ""


PAPER_TARGETS: tuple[PaperTarget, ...] = (
    PaperTarget(
        name="bb144_gross_p001",
        code="bb144_gross",
        p=0.001,
        metric="p_l_per_cycle",
        threshold=1e-10,
        min_shots_for_claim=10_000_000,
        source="arXiv:2604.08358 abstract",
        note="Gross [[144,12,12]] target near physical p=0.1%.",
    ),
    PaperTarget(
        name="bb288_double_gross_p002",
        code="bb288_double_gross",
        p=0.002,
        metric="p_l_per_cycle",
        threshold=1e-10,
        min_shots_for_claim=10_000_000,
        source="Cascade project page",
        note="Double-Gross [[288,12,18]] target near physical p=0.2%.",
    ),
)


PAPER_SURFACE_TARGETS: tuple[SurfaceSuppressionTarget, ...] = (
    SurfaceSuppressionTarget(
        name="surface_circuit_lambda_p002",
        p=0.002,
        metric="p_l_per_cycle",
        threshold=8.4,
        min_distances_for_claim=4,
        min_shots_per_distance=100_000,
        source="Cascade project page",
        note="Surface-code circuit-level suppression factor Lambda near p=0.2%.",
    ),
)


@dataclass(frozen=True)
class TargetComparison:
    target: str
    status: ComparisonStatus
    reason: str
    observed: Optional[float] = None
    observed_interval: Optional[tuple[float, float]] = None
    threshold: Optional[float] = None
    shots: int = 0
    row: Optional[dict] = None


def load_result_rows(path: str | Path) -> list[dict]:
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        return [dict(row) for row in data]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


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


def _row_distance(row: dict, fallback_experiment: Optional[str] = None) -> Optional[int]:
    if row.get("distance") is not None:
        return int(row["distance"])
    name = str(row.get("experiment") or row.get("code") or fallback_experiment or "")
    match = re.search(r"(?:^|_)d(\d+)(?:_|$)", name)
    return int(match.group(1)) if match else None


def _find_target_row(
    rows: Iterable[dict],
    target: PaperTarget,
    *,
    p_tolerance: float,
    fallback_experiment: Optional[str],
) -> Optional[dict]:
    candidates = []
    for row in rows:
        code = _row_code(row, fallback_experiment)
        if code != target.code:
            continue
        if abs(float(row.get("p", -1.0)) - target.p) > p_tolerance:
            continue
        if target.metric not in row:
            continue
        candidates.append(row)
    if not candidates:
        return None
    if target.requires_circuit_level:
        circuit_candidates = [
            row
            for row in candidates
            if "code_capacity" not in str(row.get("experiment") or fallback_experiment or "")
        ]
        if circuit_candidates:
            candidates = circuit_candidates
    return max(candidates, key=lambda row: int(row.get("shots", 0)))


def compare_rows_to_target(
    rows: Iterable[dict],
    target: PaperTarget,
    *,
    p_tolerance: float = 1e-12,
    fallback_experiment: Optional[str] = None,
) -> TargetComparison:
    row = _find_target_row(rows, target, p_tolerance=p_tolerance, fallback_experiment=fallback_experiment)
    if row is None:
        return TargetComparison(
            target=target.name,
            status="missing",
            reason=f"No result row found for code={target.code!r}, p={target.p}, metric={target.metric!r}.",
            threshold=target.threshold,
        )
    observed = float(row[target.metric])
    interval_value = row.get(f"{target.metric}_interval")
    observed_interval = None
    if interval_value is not None:
        if not isinstance(interval_value, (list, tuple)) or len(interval_value) != 2:
            raise ValueError(f"Expected {target.metric}_interval to be a length-2 list/tuple")
        observed_interval = (float(interval_value[0]), float(interval_value[1]))
    shots = int(row.get("shots", 0))
    experiment = str(row.get("experiment") or fallback_experiment or "")
    if target.requires_circuit_level and "code_capacity" in experiment:
        return TargetComparison(
            target=target.name,
            status="inconclusive",
            reason=(
                f"Found {experiment!r} at the target p-grid, but this is a code-capacity smoke row; "
                "the public paper target requires circuit-level Gross/BB evidence."
            ),
            observed=observed,
            observed_interval=observed_interval,
            threshold=target.threshold,
            shots=shots,
            row=row,
        )
    if observed > target.threshold:
        return TargetComparison(
            target=target.name,
            status="mismatch",
            reason=f"Observed {target.metric}={observed:g} is above target <= {target.threshold:g}.",
            observed=observed,
            observed_interval=observed_interval,
            threshold=target.threshold,
            shots=shots,
            row=row,
        )
    if shots < target.min_shots_for_claim:
        return TargetComparison(
            target=target.name,
            status="inconclusive",
            reason=(
                f"Observed {target.metric}={observed:g} is below target, but only {shots} shots were run; "
                f"{target.min_shots_for_claim} shots are required before claiming a match."
            ),
            observed=observed,
            observed_interval=observed_interval,
            threshold=target.threshold,
            shots=shots,
            row=row,
        )
    if observed_interval is not None and observed_interval[1] > target.threshold:
        return TargetComparison(
            target=target.name,
            status="inconclusive",
            reason=(
                f"Observed {target.metric}={observed:g} is below target, but the interval upper bound "
                f"{observed_interval[1]:g} is above target <= {target.threshold:g}."
            ),
            observed=observed,
            observed_interval=observed_interval,
            threshold=target.threshold,
            shots=shots,
            row=row,
        )
    return TargetComparison(
        target=target.name,
        status="match",
        reason=f"Observed {target.metric}={observed:g} is <= {target.threshold:g} with {shots} shots.",
        observed=observed,
        observed_interval=observed_interval,
        threshold=target.threshold,
        shots=shots,
        row=row,
    )


def _is_surface_circuit_candidate(
    row: dict,
    target: SurfaceSuppressionTarget,
    *,
    p_tolerance: float,
    fallback_experiment: Optional[str],
) -> bool:
    if _row_code(row, fallback_experiment) != "surface":
        return False
    if "p" not in row or abs(float(row["p"]) - target.p) > p_tolerance:
        return False
    if target.metric not in row or _row_distance(row, fallback_experiment) is None:
        return False
    data_mode = row.get("data_mode")
    if data_mode is not None and data_mode != "surface_stim":
        return False
    if row.get("noise_model") == "data_depolarizing":
        return False
    return True


def _best_surface_rows_by_distance(
    rows: Iterable[dict],
    target: SurfaceSuppressionTarget,
    *,
    p_tolerance: float,
    fallback_experiment: Optional[str],
) -> list[dict]:
    by_distance: dict[int, dict] = {}
    for row in rows:
        if not _is_surface_circuit_candidate(
            row,
            target,
            p_tolerance=p_tolerance,
            fallback_experiment=fallback_experiment,
        ):
            continue
        distance = _row_distance(row, fallback_experiment)
        if distance is None:
            continue
        previous = by_distance.get(distance)
        if previous is None or int(row.get("shots", 0)) > int(previous.get("shots", 0)):
            by_distance[distance] = row
    return [by_distance[distance] for distance in sorted(by_distance)]


def _fit_surface_lambda(rows: list[dict], metric: str) -> dict:
    xs = []
    ys = []
    fit_rows = []
    for row in rows:
        value = float(row[metric])
        distance = _row_distance(row)
        if distance is None:
            continue
        if not (isfinite(value) and value > 0.0):
            continue
        xs.append((distance + 1.0) / 2.0)
        ys.append(log(value))
        fit_rows.append(row)
    if len(fit_rows) < 2:
        raise ValueError("At least two positive finite surface-distance points are required")
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    sxx = sum((x - x_mean) ** 2 for x in xs)
    if sxx <= 0.0:
        raise ValueError("Surface-distance points must span at least two distances")
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / sxx
    intercept = y_mean - slope * x_mean
    residual = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    total = sum((y - y_mean) ** 2 for y in ys)
    r_squared = 1.0 if total == 0.0 and residual == 0.0 else 1.0 - residual / max(total, 1e-300)
    return {
        "lambda": exp(-slope),
        "slope_log_per_half_distance": slope,
        "intercept_log": intercept,
        "r_squared": r_squared,
        "distances": [_row_distance(row) for row in fit_rows],
        "metric_values": [float(row[metric]) for row in fit_rows],
        "shots_by_distance": [int(row.get("shots", 0)) for row in fit_rows],
        "experiments": [row.get("experiment") for row in fit_rows],
    }


def compare_rows_to_surface_suppression_target(
    rows: Iterable[dict],
    target: SurfaceSuppressionTarget,
    *,
    p_tolerance: float = 1e-12,
    fallback_experiment: Optional[str] = None,
) -> TargetComparison:
    candidates = _best_surface_rows_by_distance(
        rows,
        target,
        p_tolerance=p_tolerance,
        fallback_experiment=fallback_experiment,
    )
    if not candidates:
        return TargetComparison(
            target=target.name,
            status="missing",
            reason=(
                f"No surface circuit-level rows found for p={target.p}, metric={target.metric!r}, "
                "and a distance-scaling fit is required."
            ),
            threshold=target.threshold,
        )
    try:
        fit = _fit_surface_lambda(candidates, target.metric)
    except ValueError as exc:
        return TargetComparison(
            target=target.name,
            status="inconclusive",
            reason=f"Found {len(candidates)} surface distance row(s), but Lambda could not be fit: {exc}.",
            threshold=target.threshold,
            shots=min(int(row.get("shots", 0)) for row in candidates),
            row={
                "distances": [_row_distance(row, fallback_experiment) for row in candidates],
                "metric_values": [float(row[target.metric]) for row in candidates],
                "shots_by_distance": [int(row.get("shots", 0)) for row in candidates],
            },
        )
    observed = float(fit["lambda"])
    min_shots = min(fit["shots_by_distance"])
    if observed < target.threshold:
        return TargetComparison(
            target=target.name,
            status="mismatch",
            reason=f"Fitted surface Lambda={observed:g} is below target >= {target.threshold:g}.",
            observed=observed,
            threshold=target.threshold,
            shots=min_shots,
            row=fit,
        )
    if len(fit["distances"]) < target.min_distances_for_claim:
        return TargetComparison(
            target=target.name,
            status="inconclusive",
            reason=(
                f"Fitted surface Lambda={observed:g} is above target, but only "
                f"{len(fit['distances'])} distances were fit; {target.min_distances_for_claim} "
                "are required before claiming a match."
            ),
            observed=observed,
            threshold=target.threshold,
            shots=min_shots,
            row=fit,
        )
    if min_shots < target.min_shots_per_distance:
        return TargetComparison(
            target=target.name,
            status="inconclusive",
            reason=(
                f"Fitted surface Lambda={observed:g} is above target, but the minimum shots per "
                f"distance is {min_shots}; {target.min_shots_per_distance} are required before "
                "claiming a match."
            ),
            observed=observed,
            threshold=target.threshold,
            shots=min_shots,
            row=fit,
        )
    return TargetComparison(
        target=target.name,
        status="match",
        reason=(
            f"Fitted surface Lambda={observed:g} is >= {target.threshold:g} using "
            f"{len(fit['distances'])} distances."
        ),
        observed=observed,
        threshold=target.threshold,
        shots=min_shots,
        row=fit,
    )


def compare_result_files(
    paths: Iterable[str | Path],
    *,
    target_names: Iterable[str] = ("all",),
    fallback_experiment: Optional[str] = None,
) -> list[TargetComparison]:
    rows: list[dict] = []
    for path in paths:
        rows.extend(load_result_rows(path))
    selected = set(target_names)
    point_targets = PAPER_TARGETS if "all" in selected else tuple(t for t in PAPER_TARGETS if t.name in selected)
    surface_targets = (
        PAPER_SURFACE_TARGETS
        if "all" in selected
        else tuple(t for t in PAPER_SURFACE_TARGETS if t.name in selected)
    )
    known = {t.name for t in PAPER_TARGETS} | {t.name for t in PAPER_SURFACE_TARGETS}
    unknown = selected - {"all"} - known
    if unknown:
        raise ValueError(f"Unknown paper target(s): {sorted(unknown)}")
    comparisons = [
        compare_rows_to_target(rows, target, fallback_experiment=fallback_experiment)
        for target in point_targets
    ]
    comparisons.extend(
        compare_rows_to_surface_suppression_target(
            rows,
            target,
            fallback_experiment=fallback_experiment,
        )
        for target in surface_targets
    )
    return comparisons


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Cascade eval outputs to public paper targets.")
    parser.add_argument("inputs", nargs="+", help="JSONL eval files or JSON summary files.")
    parser.add_argument("--target", action="append", help="Target name; repeatable. Default: all.")
    parser.add_argument("--experiment", help="Fallback experiment/code name for JSONL rows without an experiment field.")
    parser.add_argument("--output", help="Optional JSON output path.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> list[dict]:
    args = parse_args(argv)
    comparisons = compare_result_files(
        args.inputs,
        target_names=args.target or ["all"],
        fallback_experiment=args.experiment,
    )
    rows = [asdict(item) for item in comparisons]
    text = json.dumps(rows, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return rows


if __name__ == "__main__":  # pragma: no cover
    main()
