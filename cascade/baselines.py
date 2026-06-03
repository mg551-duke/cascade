"""Classical baseline decoders (MWPM, BP-OSD) and a shared-shots comparison harness.

The paper's central claim is that the neural decoder *beats existing decoders*.
This module provides auditable reference baselines that decode from the exact
same Stim circuit / detector-error-model (DEM) as Cascade, so a head-to-head on
identical shots is possible.

- ``MwpmDecoder``: minimum-weight perfect matching via ``pymatching`` (surface
  codes / graphlike DEMs).
- ``BpOsdDecoder``: belief-propagation + ordered-statistics decoding via
  ``ldpc`` (BB/qLDPC circuit-level and code-capacity).

All decoders expose a uniform ``decode_batch(dets) -> pred_observables`` API so
the harness (and a Cascade model adapter) can be compared on the same shots.

Install the optional dependencies with ``pip install -e '.[baselines]'``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np

from .config import CascadeExperimentConfig, load_config, merge_p_values
from .data import build_data_source
from .metrics import (
    block_failure_rate,
    logical_error_per_cycle,
    per_observable_errors,
    wilson_interval,
)

try:  # optional baseline dependencies
    import pymatching
except Exception:  # pragma: no cover - exercised only when extra is absent
    pymatching = None

try:
    from scipy.sparse import csc_matrix
except Exception:  # pragma: no cover
    csc_matrix = None

try:
    from ldpc.bposd_decoder import BpOsdDecoder as _LdpcBpOsd
except Exception:  # pragma: no cover
    _LdpcBpOsd = None


_BASELINES_HINT = "Install baseline decoders with: pip install -e '.[baselines]'"


@dataclass(frozen=True)
class BpOsdParams:
    """BP-OSD hyperparameters (provenance-recorded in output rows)."""

    max_iter: int = 30
    bp_method: str = "product_sum"
    osd_method: str = "osd_cs"
    osd_order: int = 7


class BaselineDecoder(Protocol):
    name: str
    num_observables: int

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        ...


# --------------------------------------------------------------------------- #
# DEM -> parity-check / observable matrices
# --------------------------------------------------------------------------- #


@dataclass
class DemMatrices:
    check_matrix: "csc_matrix"  # [num_detectors, num_errors]
    observables_matrix: "csc_matrix"  # [num_observables, num_errors]
    priors: np.ndarray  # [num_errors]
    num_detectors: int
    num_observables: int


def dem_to_matrices(dem) -> DemMatrices:
    """Flatten a Stim DEM into (H, observables, priors) over GF(2).

    Each ``error(p)`` instruction becomes one column; detector targets populate
    ``H`` and logical-observable targets populate the observables matrix.
    """
    if csc_matrix is None:
        raise RuntimeError(f"scipy is required for DEM matrix conversion. {_BASELINES_HINT}")
    flat = dem.flattened()
    det_rows: List[int] = []
    det_cols: List[int] = []
    obs_rows: List[int] = []
    obs_cols: List[int] = []
    priors: List[float] = []
    col = 0
    for inst in flat:
        if inst.type != "error":
            continue
        priors.append(float(inst.args_copy()[0]))
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                det_rows.append(int(target.val))
                det_cols.append(col)
            elif target.is_logical_observable_id():
                obs_rows.append(int(target.val))
                obs_cols.append(col)
        col += 1
    num_errors = col
    num_detectors = int(flat.num_detectors)
    num_observables = int(flat.num_observables)
    check_matrix = csc_matrix(
        (np.ones(len(det_rows), dtype=np.uint8), (det_rows, det_cols)),
        shape=(num_detectors, num_errors),
    )
    observables_matrix = csc_matrix(
        (np.ones(len(obs_rows), dtype=np.uint8), (obs_rows, obs_cols)),
        shape=(num_observables, num_errors),
    )
    return DemMatrices(
        check_matrix=check_matrix,
        observables_matrix=observables_matrix,
        priors=np.asarray(priors, dtype=np.float64),
        num_detectors=num_detectors,
        num_observables=num_observables,
    )


# --------------------------------------------------------------------------- #
# Decoders
# --------------------------------------------------------------------------- #


class MwpmDecoder:
    """Minimum-weight perfect matching from a (decomposed) Stim DEM."""

    name = "mwpm"

    def __init__(self, dem):
        if pymatching is None:
            raise RuntimeError(f"pymatching is required for MWPM. {_BASELINES_HINT}")
        self.matching = pymatching.Matching.from_detector_error_model(dem)
        self.num_observables = int(dem.num_observables)

    @classmethod
    def from_check_matrix(
        cls,
        check_matrix: np.ndarray,
        observables_matrix: np.ndarray,
        p: float,
        *,
        weights: Optional[np.ndarray] = None,
    ) -> "MwpmDecoder":
        """MWPM for a graphlike code-capacity check matrix (e.g. surface code).

        Each column of ``check_matrix`` (a data-qubit fault) must touch at most
        two checks for the matching graph to be well-defined.
        """
        if pymatching is None:
            raise RuntimeError(f"pymatching is required for MWPM. {_BASELINES_HINT}")
        if csc_matrix is None:
            raise RuntimeError(f"scipy is required for MWPM from a check matrix. {_BASELINES_HINT}")
        check = csc_matrix(np.asarray(check_matrix, dtype=np.uint8))
        faults = csc_matrix(np.asarray(observables_matrix, dtype=np.uint8))
        if weights is None:
            rate = float(np.clip(p, 1e-12, 1.0 - 1e-12))
            weights = np.full(check.shape[1], np.log((1.0 - rate) / rate), dtype=np.float64)
        self = cls.__new__(cls)
        self.matching = pymatching.Matching.from_check_matrix(
            check, weights=weights, faults_matrix=faults
        )
        self.num_observables = int(faults.shape[0])
        return self

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        shots = dets.shape[0]
        predicted = self.matching.decode_batch(np.ascontiguousarray(dets, dtype=np.uint8))
        return np.asarray(predicted, dtype=np.uint8).reshape(shots, self.num_observables).astype(bool)


class BpOsdDecoder:
    """Belief-propagation + ordered-statistics decoding via ``ldpc``."""

    name = "bposd"

    def __init__(
        self,
        check_matrix: "csc_matrix",
        observables_matrix: np.ndarray,
        priors: np.ndarray,
        params: BpOsdParams = BpOsdParams(),
    ):
        if _LdpcBpOsd is None or csc_matrix is None:
            raise RuntimeError(f"ldpc + scipy are required for BP-OSD. {_BASELINES_HINT}")
        self.params = params
        error_channel = np.clip(np.asarray(priors, dtype=np.float64), 1e-12, 1.0 - 1e-12)
        self._decoder = _LdpcBpOsd(
            check_matrix,
            error_channel=list(error_channel),
            max_iter=params.max_iter,
            bp_method=params.bp_method,
            osd_method=params.osd_method,
            osd_order=params.osd_order,
        )
        self._observables = np.asarray(observables_matrix, dtype=np.uint8)
        self.num_observables = int(self._observables.shape[0])

    @classmethod
    def from_dem(cls, dem, params: BpOsdParams = BpOsdParams()) -> "BpOsdDecoder":
        mats = dem_to_matrices(dem)
        return cls(mats.check_matrix, mats.observables_matrix.toarray(), mats.priors, params)

    @classmethod
    def from_check_matrix(
        cls,
        check_matrix: np.ndarray,
        observables_matrix: np.ndarray,
        p: float,
        params: BpOsdParams = BpOsdParams(),
    ) -> "BpOsdDecoder":
        if csc_matrix is None:
            raise RuntimeError(f"scipy is required for BP-OSD. {_BASELINES_HINT}")
        check = csc_matrix(np.asarray(check_matrix, dtype=np.uint8))
        priors = np.full(check.shape[1], float(p), dtype=np.float64)
        return cls(check, observables_matrix, priors, params)

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        shots = dets.shape[0]
        out = np.zeros((shots, self.num_observables), dtype=bool)
        observables = self._observables
        decode = self._decoder.decode
        for i in range(shots):
            error_hat = decode(np.ascontiguousarray(dets[i], dtype=np.uint8))
            out[i] = (observables @ error_hat) & 1
        return out


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #


def _stim_circuit_for_source(source, p: float):
    task = source.task
    if hasattr(task, "circuit"):  # SurfaceStimTask
        return task.circuit(p)
    if hasattr(task, "circuit_for_p"):  # BBCircuitLevelTask
        return task.circuit_for_p(p)
    return None


def _sample_dets_obs(source, shots: int, p: float):
    out = source.task.sample(shots, p)
    if len(out) == 3:  # BB code-capacity: (syndrome, labels, errors)
        syndrome, labels, _ = out
        return np.asarray(syndrome, dtype=bool), np.asarray(labels, dtype=bool)
    dets, obs = out
    return np.asarray(dets, dtype=bool), np.asarray(obs, dtype=bool)


def default_decoder_names(config: CascadeExperimentConfig) -> List[str]:
    """MWPM is graphlike-only -> surface; BP-OSD is the general qLDPC baseline."""
    if config.model.code_family == "surface":
        return ["mwpm"]
    return ["bposd"]


def build_baseline_decoders(
    source,
    config: CascadeExperimentConfig,
    p: float,
    which: Sequence[str],
    bposd_params: BpOsdParams = BpOsdParams(),
) -> Dict[str, BaselineDecoder]:
    decoders: Dict[str, BaselineDecoder] = {}
    family = config.model.code_family
    data_mode = config.model.data_mode
    circuit = _stim_circuit_for_source(source, p)
    if circuit is not None:
        if "mwpm" in which:
            dem_graphlike = circuit.detector_error_model(decompose_errors=True)
            decoders["mwpm"] = MwpmDecoder(dem_graphlike)
        if "bposd" in which:
            dem_full = circuit.detector_error_model(decompose_errors=False)
            decoders["bposd"] = BpOsdDecoder.from_dem(dem_full, bposd_params)
        return decoders
    if family == "surface" and data_mode == "surface_code_capacity":
        check_matrix = source.task.check_matrix
        observables = source.task.observables_matrix
        if "mwpm" in which:
            decoders["mwpm"] = MwpmDecoder.from_check_matrix(check_matrix, observables, p)
        if "bposd" in which:
            decoders["bposd"] = BpOsdDecoder.from_check_matrix(check_matrix, observables, p, bposd_params)
        return decoders
    if family == "bb" and data_mode == "bb_code_capacity":
        if "mwpm" in which:
            raise ValueError("MWPM is not applicable to BB code-capacity; use bposd.")
        geometry = source.geometry
        if config.model.task_basis == "x":
            check_matrix, observables = geometry.hz, geometry.logicals.logical_z
        else:
            check_matrix, observables = geometry.hx, geometry.logicals.logical_x
        decoders["bposd"] = BpOsdDecoder.from_check_matrix(check_matrix, observables, p, bposd_params)
        return decoders
    raise ValueError(f"No baseline decoder path for family={family!r} data_mode={data_mode!r}")


def _result_code(config: CascadeExperimentConfig) -> str:
    if config.model.code_family == "bb":
        return config.model.bb_spec or "bb"
    return f"surface_rotated_d{config.model.distance}"


def _metrics_row(
    predicted: np.ndarray,
    observed: np.ndarray,
    *,
    decoder: str,
    config: CascadeExperimentConfig,
    p: float,
    seconds: float,
) -> dict:
    shots = int(observed.shape[0])
    num_obs = int(observed.shape[1])
    rounds = int(config.model.rounds)
    p_block, block_errors = block_failure_rate(predicted, observed)
    block_lo, block_hi = wilson_interval(block_errors, shots)
    no_flip_pred = np.zeros_like(observed, dtype=bool)
    no_flip_p_block, no_flip_errors = block_failure_rate(no_flip_pred, observed)
    nf_lo, nf_hi = wilson_interval(no_flip_errors, shots)
    return {
        "experiment": f"{decoder}_{_result_code(config)}",
        "decoder": decoder,
        "code": _result_code(config),
        "code_family": config.model.code_family,
        "data_mode": config.model.data_mode,
        "task_basis": config.model.task_basis,
        "distance": config.model.distance,
        "rounds": rounds,
        "num_observables": num_obs,
        "noise_model": config.noise.model,
        "p": float(p),
        "shots": shots,
        "block_errors": int(block_errors),
        "p_block": float(p_block),
        "p_block_interval": [block_lo, block_hi],
        "p_l_per_cycle": logical_error_per_cycle(p_block, num_obs, rounds),
        "p_l_per_cycle_interval": [
            logical_error_per_cycle(block_lo, num_obs, rounds),
            logical_error_per_cycle(block_hi, num_obs, rounds),
        ],
        "no_flip_block_errors": int(no_flip_errors),
        "no_flip_p_block": float(no_flip_p_block),
        "no_flip_p_l_per_cycle": logical_error_per_cycle(no_flip_p_block, num_obs, rounds),
        "no_flip_p_block_interval": [nf_lo, nf_hi],
        "per_observable_errors": per_observable_errors(predicted, observed).tolist(),
        "seconds": float(seconds),
    }


def evaluate_decoders_on_config(
    config: CascadeExperimentConfig,
    p_values: Sequence[float],
    which: Sequence[str],
    *,
    max_shots: int = 20000,
    max_errors: Optional[int] = None,
    batch_size: int = 4096,
    bposd_params: BpOsdParams = BpOsdParams(),
    extra_decoders: Optional[Dict[str, BaselineDecoder]] = None,
    seed: Optional[int] = None,
) -> List[dict]:
    """Decode the same sampled shots with every requested decoder.

    ``extra_decoders`` lets callers inject a Cascade-model adapter so the neural
    decoder is scored on identical shots as the classical baselines.
    """
    source = build_data_source(config)
    if seed is not None and hasattr(source, "task") and hasattr(source.task, "rng"):
        try:
            source.task.rng = np.random.default_rng(int(seed))
        except Exception:
            pass
    rows: List[dict] = []
    for p in p_values:
        decoders: Dict[str, BaselineDecoder] = dict(
            build_baseline_decoders(source, config, p, which, bposd_params)
        )
        for name, decoder in (extra_decoders or {}).items():
            decoders[name] = decoder
        pred_chunks: Dict[str, List[np.ndarray]] = {name: [] for name in decoders}
        obs_chunks: List[np.ndarray] = []
        error_counts: Dict[str, int] = {name: 0 for name in decoders}
        seconds: Dict[str, float] = {name: 0.0 for name in decoders}
        shots_done = 0
        while shots_done < max_shots:
            take = min(batch_size, max_shots - shots_done)
            dets, obs = _sample_dets_obs(source, take, p)
            obs_chunks.append(obs)
            for name, decoder in decoders.items():
                start = time.perf_counter()
                pred = decoder.decode_batch(dets)
                seconds[name] += time.perf_counter() - start
                pred_chunks[name].append(pred)
                error_counts[name] += int((pred != obs).any(axis=1).sum())
            shots_done += take
            if max_errors is not None and all(c >= max_errors for c in error_counts.values()):
                break
        observed = np.concatenate(obs_chunks, axis=0)
        for name in decoders:
            predicted = np.concatenate(pred_chunks[name], axis=0)
            rows.append(_metrics_row(predicted, observed, decoder=name, config=config, p=p, seconds=seconds[name]))
    return rows


class CascadeModelDecoder:
    """Adapter that scores a trained Cascade model on the same shots as baselines."""

    name = "cascade"

    def __init__(self, model, tensorizer, device, num_observables: int):
        self.model = model
        self.tensorizer = tensorizer
        self.device = device
        self.num_observables = int(num_observables)

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        import torch

        inputs = self.tensorizer.tensorize(np.asarray(dets, dtype=bool))
        tensor = torch.from_numpy(inputs).to(device=self.device, dtype=torch.float32)
        if tensor.ndim == 5:
            tensor = tensor.contiguous(memory_format=torch.channels_last_3d)
        with torch.no_grad():
            logits = self.model(tensor)
        array = logits.detach().float().cpu().numpy()
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        return array > 0


def build_cascade_decoder(
    checkpoint: str | Path,
    device_name: str = "auto",
    use_ema: bool = True,
) -> tuple[CascadeExperimentConfig, CascadeModelDecoder]:
    """Load a checkpoint and return (its config, a shared-shots Cascade adapter)."""
    from .eval import load_model_from_checkpoint
    from .train import resolve_device

    device = resolve_device(device_name)
    config, source, model, _ = load_model_from_checkpoint(checkpoint, device, use_ema=use_ema)
    decoder = CascadeModelDecoder(model, source.tensorizer, device, model.num_observables)
    return config, decoder


def write_rows(rows: List[dict], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def _parse_decoders(value: str, config: CascadeExperimentConfig) -> List[str]:
    if value == "auto":
        return default_decoder_names(config)
    if value == "all":
        return ["mwpm", "bposd"] if config.model.code_family == "surface" else ["bposd"]
    return [v.strip() for v in value.split(",") if v.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run classical baseline decoders (and optionally a Cascade checkpoint) "
        "on identical shots from a Cascade config."
    )
    parser.add_argument("--config", help="Cascade experiment YAML config.")
    parser.add_argument("--checkpoint", help="Cascade checkpoint; adds a 'cascade' decoder on identical shots.")
    parser.add_argument("--device", default="auto", help="Device for the Cascade arm (auto|cpu|cuda...).")
    parser.add_argument("--no-ema", action="store_true", help="Use raw weights instead of EMA for the Cascade arm.")
    parser.add_argument("--p-values", help="Comma-separated physical error rates (default: config eval grid).")
    parser.add_argument("--decoder", default="auto", help="auto|all|mwpm|bposd or comma list.")
    parser.add_argument("--max-shots", type=int, default=20000)
    parser.add_argument("--max-errors", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--bposd-max-iter", type=int, default=30)
    parser.add_argument("--bposd-order", type=int, default=7)
    parser.add_argument("--bposd-method", default="osd_cs")
    parser.add_argument("--output", default="baseline_eval.jsonl")
    return parser.parse_args(argv)


def _print_comparison(rows: List[dict]) -> None:
    by_p: Dict[float, Dict[str, dict]] = {}
    for row in rows:
        by_p.setdefault(row["p"], {})[row["decoder"]] = row
    for p in sorted(by_p):
        group = by_p[p]
        for decoder in sorted(group):
            row = group[decoder]
            print(
                f"{decoder:>8}  p={p:.4g}  shots={row['shots']}  "
                f"p_block={row['p_block']:.4g}  p_l/cyc={row['p_l_per_cycle']:.4g}  "
                f"(no-flip p_block={row['no_flip_p_block']:.4g})"
            )
        if "cascade" in group:
            cascade_block = group["cascade"]["p_block"]
            for decoder, row in group.items():
                if decoder == "cascade":
                    continue
                verdict = "BEATS" if cascade_block < row["p_block"] else "does NOT beat"
                print(f"          -> cascade {verdict} {decoder} at p={p:.4g}")


def main(argv: Optional[Sequence[str]] = None) -> List[dict]:
    args = parse_args(argv)
    extra_decoders: Optional[Dict[str, BaselineDecoder]] = None
    if args.checkpoint:
        config, cascade_decoder = build_cascade_decoder(args.checkpoint, args.device, not args.no_ema)
        extra_decoders = {"cascade": cascade_decoder}
        if args.config:
            print("Note: --checkpoint provided; using the checkpoint's config for geometry/circuit.")
    elif args.config:
        config = load_config(args.config)
    else:
        raise SystemExit("compare_decoders requires --config and/or --checkpoint")

    p_values = merge_p_values(config.eval.p_values, args.p_values)
    which = _parse_decoders(args.decoder, config)
    bposd_params = BpOsdParams(
        max_iter=args.bposd_max_iter,
        osd_order=args.bposd_order,
        osd_method=args.bposd_method,
    )
    rows = evaluate_decoders_on_config(
        config,
        p_values,
        which,
        max_shots=args.max_shots,
        max_errors=args.max_errors,
        batch_size=args.batch_size,
        bposd_params=bposd_params,
        extra_decoders=extra_decoders,
        seed=args.seed,
    )
    write_rows(rows, args.output)
    _print_comparison(rows)
    return rows


if __name__ == "__main__":  # pragma: no cover
    main()
