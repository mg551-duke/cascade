from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Dict, Literal, Optional

import numpy as np

from .config import NoiseConfig
from .tensorize import TensorBatch, ensure_bool_array

try:
    import stim
except Exception:  # pragma: no cover - optional dependency guard
    stim = None


MemoryBasis = Literal["x", "z"]


@dataclass(frozen=True)
class SurfaceDetectorGeometry:
    detector_coords: np.ndarray
    detector_sites: np.ndarray
    valid_mask: np.ndarray
    logical_support_mask: np.ndarray
    data_scatter_weights: np.ndarray
    logical_data_supports: np.ndarray
    final_data_qubits: tuple[int, ...]
    observable_data_qubits: tuple[tuple[int, ...], ...]
    detector_record_qubits: tuple[tuple[int, ...], ...]
    check_data_neighbors: dict[int, tuple[int, ...]]
    data_qubit_coords: dict[int, tuple[float, float]]
    coord_axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    num_detectors: int
    num_observables: int
    strong_id: str


def _surface_task_name(memory_basis: MemoryBasis) -> str:
    if memory_basis == "x":
        return "surface_code:rotated_memory_x"
    if memory_basis == "z":
        return "surface_code:rotated_memory_z"
    raise ValueError(f"Unsupported surface memory basis {memory_basis!r}")


def _coord_components(coord: tuple[float, ...] | list[float]) -> tuple[float, float, float]:
    if len(coord) >= 3:
        return float(coord[2]), float(coord[0]), float(coord[1])
    if len(coord) == 2:
        return 0.0, float(coord[0]), float(coord[1])
    if len(coord) == 1:
        return 0.0, float(coord[0]), 0.0
    return 0.0, 0.0, 0.0


def _is_measurement_instruction(name: str) -> bool:
    return name in {"M", "MX", "MY", "MR", "MRX", "MRY"}


def _observable_data_qubits(circuit: "stim.Circuit") -> tuple[tuple[int, ...], ...]:
    measured_qubits: list[int] = []
    by_observable: dict[int, set[int]] = {}
    for instruction in circuit.flattened():
        name = instruction.name
        targets = instruction.targets_copy()
        if _is_measurement_instruction(name):
            for target in targets:
                if getattr(target, "is_measurement_record_target", False):
                    continue
                if getattr(target, "is_combiner", False):
                    continue
                measured_qubits.append(int(target.value))
        elif name == "OBSERVABLE_INCLUDE":
            args = instruction.gate_args_copy()
            obs_index = int(args[0]) if args else 0
            support = by_observable.setdefault(obs_index, set())
            for target in targets:
                if not getattr(target, "is_measurement_record_target", False):
                    continue
                record_index = len(measured_qubits) + int(target.value)
                if 0 <= record_index < len(measured_qubits):
                    support.add(measured_qubits[record_index])
    if not by_observable:
        return tuple()
    return tuple(tuple(sorted(by_observable.get(i, set()))) for i in range(max(by_observable) + 1))


def _detector_record_qubits(circuit: "stim.Circuit") -> tuple[tuple[int, ...], ...]:
    measured_qubits: list[int] = []
    detectors: list[tuple[int, ...]] = []
    for instruction in circuit.flattened():
        name = instruction.name
        targets = instruction.targets_copy()
        if _is_measurement_instruction(name):
            for target in targets:
                if getattr(target, "is_measurement_record_target", False):
                    continue
                if getattr(target, "is_combiner", False):
                    continue
                measured_qubits.append(int(target.value))
        elif name == "DETECTOR":
            qubits = set()
            for target in targets:
                if not getattr(target, "is_measurement_record_target", False):
                    continue
                record_index = len(measured_qubits) + int(target.value)
                if 0 <= record_index < len(measured_qubits):
                    qubits.add(measured_qubits[record_index])
            detectors.append(tuple(sorted(qubits)))
    return tuple(detectors)


def _final_data_qubits(circuit: "stim.Circuit") -> tuple[int, ...]:
    current_measurement_block: list[int] = []
    last_measurement_block: list[int] = []
    previous_was_measurement = False
    for instruction in circuit.flattened():
        name = instruction.name
        if _is_measurement_instruction(name):
            qubits = [
                int(target.value)
                for target in instruction.targets_copy()
                if not getattr(target, "is_measurement_record_target", False)
                and not getattr(target, "is_combiner", False)
            ]
            if previous_was_measurement:
                current_measurement_block.extend(qubits)
            else:
                current_measurement_block = list(qubits)
            last_measurement_block = list(current_measurement_block)
            previous_was_measurement = True
        else:
            previous_was_measurement = False
    return tuple(last_measurement_block)


def _surface_check_data_neighbors(
    circuit: "stim.Circuit",
    final_data_qubits: tuple[int, ...],
) -> dict[int, tuple[int, ...]]:
    data_qubits = set(final_data_qubits)
    neighbors: dict[int, set[int]] = {}
    for instruction in circuit.flattened():
        if instruction.name != "CX":
            continue
        targets = [
            int(target.value)
            for target in instruction.targets_copy()
            if not getattr(target, "is_combiner", False)
        ]
        for i in range(0, len(targets), 2):
            pair = targets[i : i + 2]
            if len(pair) != 2:
                continue
            a, b = pair
            if a in data_qubits and b not in data_qubits:
                neighbors.setdefault(b, set()).add(a)
            elif b in data_qubits and a not in data_qubits:
                neighbors.setdefault(a, set()).add(b)
    return {check: tuple(sorted(data)) for check, data in sorted(neighbors.items())}


def _surface_logical_support_mask(
    *,
    observable_data_qubits: tuple[tuple[int, ...], ...],
    qubit_coords: dict[int, tuple[float, float]],
    coord_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    valid_mask: np.ndarray,
) -> np.ndarray:
    t_axis, x_axis, y_axis = coord_axes
    num_observables = max(1, len(observable_data_qubits))
    support = np.zeros((num_observables, len(t_axis), len(x_axis), len(y_axis)), dtype=np.bool_)
    valid_indices_by_t = [np.argwhere(valid_mask[t]) for t in range(len(t_axis))]
    for obs_index, qubits in enumerate(observable_data_qubits):
        for qubit in qubits:
            if qubit not in qubit_coords:
                continue
            qx, qy = qubit_coords[qubit]
            for t, valid_indices in enumerate(valid_indices_by_t):
                if valid_indices.size == 0:
                    continue
                distances = np.abs(x_axis[valid_indices[:, 0]] - qx) + np.abs(y_axis[valid_indices[:, 1]] - qy)
                best = distances == distances.min()
                for xi, yi in valid_indices[best]:
                    support[obs_index, t, xi, yi] = True
    if not support.any():
        support[:] = valid_mask[None]
    return support


def _surface_logical_data_supports(
    *,
    final_data_qubits: tuple[int, ...],
    observable_data_qubits: tuple[tuple[int, ...], ...],
    num_observables: int,
) -> np.ndarray:
    supports = np.zeros((num_observables, len(final_data_qubits)), dtype=np.bool_)
    qubit_to_index = {qubit: i for i, qubit in enumerate(final_data_qubits)}
    for obs_index, qubits in enumerate(observable_data_qubits[:num_observables]):
        for qubit in qubits:
            if qubit in qubit_to_index:
                supports[obs_index, qubit_to_index[qubit]] = True
    for obs_index in range(num_observables):
        if not supports[obs_index].any() and len(final_data_qubits):
            supports[obs_index] = True
    return supports


def _surface_data_scatter_weights(
    *,
    final_data_qubits: tuple[int, ...],
    detector_sites: np.ndarray,
    detector_record_qubits: tuple[tuple[int, ...], ...],
    check_data_neighbors: dict[int, tuple[int, ...]],
    qubit_coords: dict[int, tuple[float, float]],
    coord_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    valid_mask: np.ndarray,
) -> np.ndarray:
    t_axis, x_axis, y_axis = coord_axes
    weights = np.zeros((len(final_data_qubits), len(t_axis), len(x_axis), len(y_axis)), dtype=np.float32)
    valid_indices_by_t = [np.argwhere(valid_mask[t]) for t in range(len(t_axis))]
    fallback = valid_mask.astype(np.float32)
    fallback_sum = float(fallback.sum())
    for data_index, qubit in enumerate(final_data_qubits):
        schedule_detector_indices = []
        for detector_index, record_qubits in enumerate(detector_record_qubits):
            if qubit in record_qubits or any(
                qubit in check_data_neighbors.get(record_qubit, ()) for record_qubit in record_qubits
            ):
                schedule_detector_indices.append(detector_index)
        if schedule_detector_indices:
            value = 1.0 / float(len(schedule_detector_indices))
            for detector_index in schedule_detector_indices:
                t, x, y = detector_sites[detector_index]
                weights[data_index, t, x, y] += value
            continue
        if qubit not in qubit_coords:
            if fallback_sum:
                weights[data_index] = fallback / fallback_sum
            continue
        qx, qy = qubit_coords[qubit]
        for t, valid_indices in enumerate(valid_indices_by_t):
            if valid_indices.size == 0:
                continue
            distances = np.abs(x_axis[valid_indices[:, 0]] - qx) + np.abs(y_axis[valid_indices[:, 1]] - qy)
            best = distances == distances.min()
            selected = valid_indices[best]
            if selected.size == 0:
                continue
            value = 1.0 / float(len(selected))
            for xi, yi in selected:
                weights[data_index, t, xi, yi] = value
        total = float(weights[data_index].sum())
        if total:
            weights[data_index] /= total
        elif fallback_sum:
            weights[data_index] = fallback / fallback_sum
    return weights


def surface_detector_geometry(circuit: "stim.Circuit") -> SurfaceDetectorGeometry:
    coord_map: Dict[int, list[float]] = circuit.get_detector_coordinates()
    num_detectors = circuit.num_detectors
    raw = np.zeros((num_detectors, 3), dtype=np.float64)
    for i in range(num_detectors):
        raw[i] = _coord_components(coord_map.get(i, (float(i), 0.0, 0.0)))
    t_axis = np.array(sorted(set(raw[:, 0].tolist())), dtype=np.float64)
    x_axis = np.array(sorted(set(raw[:, 1].tolist())), dtype=np.float64)
    y_axis = np.array(sorted(set(raw[:, 2].tolist())), dtype=np.float64)
    t_lookup = {v: i for i, v in enumerate(t_axis.tolist())}
    x_lookup = {v: i for i, v in enumerate(x_axis.tolist())}
    y_lookup = {v: i for i, v in enumerate(y_axis.tolist())}
    sites = np.zeros((num_detectors, 3), dtype=np.int64)
    mask = np.zeros((len(t_axis), len(x_axis), len(y_axis)), dtype=np.bool_)
    for i, (t, x, y) in enumerate(raw):
        site = (t_lookup[float(t)], x_lookup[float(x)], y_lookup[float(y)])
        sites[i] = site
        mask[site] = True
    qubit_coords = {
        int(qubit): (float(coords[0]), float(coords[1]))
        for qubit, coords in circuit.get_final_qubit_coordinates().items()
        if len(coords) >= 2
    }
    final_data_qubits = _final_data_qubits(circuit)
    observable_data_qubits = _observable_data_qubits(circuit)
    detector_record_qubits = _detector_record_qubits(circuit)
    check_data_neighbors = _surface_check_data_neighbors(circuit, final_data_qubits)
    support_mask = _surface_logical_support_mask(
        observable_data_qubits=observable_data_qubits,
        qubit_coords=qubit_coords,
        coord_axes=(t_axis, x_axis, y_axis),
        valid_mask=mask,
    )
    logical_data_supports = _surface_logical_data_supports(
        final_data_qubits=final_data_qubits,
        observable_data_qubits=observable_data_qubits,
        num_observables=circuit.num_observables,
    )
    data_scatter_weights = _surface_data_scatter_weights(
        final_data_qubits=final_data_qubits,
        detector_sites=sites,
        detector_record_qubits=detector_record_qubits,
        check_data_neighbors=check_data_neighbors,
        qubit_coords=qubit_coords,
        coord_axes=(t_axis, x_axis, y_axis),
        valid_mask=mask,
    )
    circuit_hash = sha256(str(circuit).encode("utf-8")).hexdigest()
    strong_id = f"surface:{num_detectors}:{circuit.num_observables}:{circuit_hash}"
    return SurfaceDetectorGeometry(
        detector_coords=raw,
        detector_sites=sites,
        valid_mask=mask,
        logical_support_mask=support_mask,
        data_scatter_weights=data_scatter_weights,
        logical_data_supports=logical_data_supports,
        final_data_qubits=final_data_qubits,
        observable_data_qubits=observable_data_qubits,
        detector_record_qubits=detector_record_qubits,
        check_data_neighbors=check_data_neighbors,
        data_qubit_coords=qubit_coords,
        coord_axes=(t_axis, x_axis, y_axis),
        num_detectors=num_detectors,
        num_observables=circuit.num_observables,
        strong_id=strong_id,
    )


@dataclass
class SurfaceTensorizer:
    geometry: SurfaceDetectorGeometry
    include_valid_channel: bool = True

    @property
    def input_channels(self) -> int:
        return 2 if self.include_valid_channel else 1

    def tensorize(self, dets: np.ndarray) -> np.ndarray:
        dets = ensure_bool_array(dets)
        if dets.ndim != 2 or dets.shape[1] != self.geometry.num_detectors:
            raise ValueError(
                f"Expected detector bits [B,{self.geometry.num_detectors}], got {tuple(dets.shape)}"
            )
        batch = dets.shape[0]
        t, x, y = self.geometry.valid_mask.shape
        channels = self.input_channels
        out = np.zeros((batch, channels, t, x, y), dtype=np.float32)
        sites = self.geometry.detector_sites
        out[:, 0, sites[:, 0], sites[:, 1], sites[:, 2]] = dets.astype(np.float32)
        if self.include_valid_channel:
            out[:, 1] = self.geometry.valid_mask.astype(np.float32)[None, :, :, :]
        return out


@dataclass
class SurfaceStimTask:
    distance: int
    rounds: int
    memory_basis: MemoryBasis
    noise: NoiseConfig
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if stim is None:
            raise RuntimeError("stim is required for SurfaceStimTask")
        self._sampler_cache: dict[float, object] = {}
        self._circuit_cache: dict[float, stim.Circuit] = {}

    def circuit(self, p: Optional[float] = None) -> "stim.Circuit":
        key = self.noise.p if p is None else float(p)
        if key not in self._circuit_cache:
            self._circuit_cache[key] = stim.Circuit.generated(
                _surface_task_name(self.memory_basis),
                distance=self.distance,
                rounds=self.rounds,
                **self.noise.stim_kwargs(key),
            )
        return self._circuit_cache[key]

    def sampler(self, p: Optional[float] = None):
        key = self.noise.p if p is None else float(p)
        if key not in self._sampler_cache:
            self._sampler_cache[key] = self.circuit(key).compile_detector_sampler(seed=self.seed)
        return self._sampler_cache[key]

    def make_tensorizer(self, p: Optional[float] = None) -> SurfaceTensorizer:
        return SurfaceTensorizer(surface_detector_geometry(self.circuit(p)))

    def sample(self, batch_size: int, p: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
        dets, obs = self.sampler(p).sample(shots=batch_size, separate_observables=True)
        return ensure_bool_array(dets), ensure_bool_array(obs)

    def sample_tensor_batch(self, batch_size: int, p: Optional[float] = None) -> TensorBatch:
        dets, obs = self.sample(batch_size, p)
        tensorizer = self.make_tensorizer(p)
        return TensorBatch(inputs=tensorizer.tensorize(dets), observables=obs.astype(np.float32))
