from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Optional

import numpy as np

from .geometry import (
    CSSLogicalOperators,
    as_gf2,
    css_logical_operators,
    gf2_rank,
    gf2_vector_matmul,
    stable_array_hash,
    support_mask_from_logicals,
)
from .config import NoiseConfig
from .tensorize import TensorBatch

try:
    import stim
except Exception:  # pragma: no cover - optional dependency guard
    stim = None


BBTaskBasis = Literal["x", "z"]


@dataclass(frozen=True)
class BBCodeSpec:
    name: str
    ell: int
    m: int
    a: tuple[int, int, int]
    b: tuple[int, int, int]
    expected_n: int
    expected_k: int
    expected_d: Optional[int] = None

    @property
    def n(self) -> int:
        return 2 * self.ell * self.m

    @property
    def num_checks(self) -> int:
        return self.ell * self.m

    @property
    def a_offsets(self) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        return ((self.a[0], 0), (0, self.a[1]), (0, self.a[2]))

    @property
    def b_offsets(self) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        return ((0, self.b[0]), (self.b[1], 0), (self.b[2], 0))


BUILTIN_BB_SPECS: dict[str, BBCodeSpec] = {
    "bb72": BBCodeSpec("bb72", ell=6, m=6, a=(3, 1, 2), b=(3, 1, 2), expected_n=72, expected_k=12, expected_d=6),
    "bb144_gross": BBCodeSpec(
        "bb144_gross", ell=12, m=6, a=(3, 1, 2), b=(3, 1, 2), expected_n=144, expected_k=12, expected_d=12
    ),
    "bb288_double_gross": BBCodeSpec(
        "bb288_double_gross", ell=12, m=12, a=(3, 2, 7), b=(3, 1, 2), expected_n=288, expected_k=12, expected_d=18
    ),
}


def get_bb_spec(name: str) -> BBCodeSpec:
    try:
        return BUILTIN_BB_SPECS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown BB spec {name!r}; available: {sorted(BUILTIN_BB_SPECS)}") from exc


def _coord_index(x: int, y: int, m: int) -> int:
    return x * m + y


def _shift_matrix(ell: int, m: int, offsets: Iterable[tuple[int, int]]) -> np.ndarray:
    mat = np.zeros((ell * m, ell * m), dtype=np.uint8)
    for x in range(ell):
        for y in range(m):
            row = _coord_index(x, y, m)
            for dx, dy in offsets:
                col = _coord_index((x + dx) % ell, (y + dy) % m, m)
                mat[row, col] ^= 1
    return mat


def bb_css_matrices(spec: BBCodeSpec) -> tuple[np.ndarray, np.ndarray]:
    if spec.n != spec.expected_n:
        raise ValueError(f"{spec.name} expected n={spec.expected_n}, got {spec.n}")
    a = _shift_matrix(spec.ell, spec.m, spec.a_offsets)
    b = _shift_matrix(spec.ell, spec.m, spec.b_offsets)
    hx = np.concatenate([a, b], axis=1).astype(np.uint8, copy=False)
    hz = np.concatenate([b.T, a.T], axis=1).astype(np.uint8, copy=False)
    overlap = (hx @ hz.T) & 1
    if np.any(overlap):
        raise ValueError(f"{spec.name} does not satisfy H_X H_Z^T == 0 mod 2")
    return hx, hz


@dataclass(frozen=True)
class BBCodeGeometry:
    spec: BBCodeSpec
    hx: np.ndarray
    hz: np.ndarray
    logicals: CSSLogicalOperators
    rounds: int = 1
    valid_mask_override: Optional[np.ndarray] = None

    @classmethod
    def from_spec(
        cls,
        spec: BBCodeSpec | str,
        rounds: int = 1,
        valid_mask_override: Optional[np.ndarray] = None,
    ) -> "BBCodeGeometry":
        if isinstance(spec, str):
            spec = get_bb_spec(spec)
        hx, hz = bb_css_matrices(spec)
        logicals = css_logical_operators(hx, hz)
        if logicals.k != spec.expected_k:
            raise ValueError(f"{spec.name} expected k={spec.expected_k}, got {logicals.k}")
        return cls(spec=spec, hx=hx, hz=hz, logicals=logicals, rounds=rounds, valid_mask_override=valid_mask_override)

    @property
    def num_detectors(self) -> int:
        if self.valid_mask_override is not None:
            return int(self.valid_mask.sum())
        return self.rounds * 2 * self.spec.num_checks

    @property
    def num_observables(self) -> int:
        return self.logicals.k

    @property
    def valid_mask(self) -> np.ndarray:
        if self.valid_mask_override is not None:
            return self.valid_mask_override.astype(np.bool_, copy=False)
        return np.ones((self.rounds, 2, self.spec.ell, self.spec.m), dtype=np.bool_)

    @property
    def detector_coords(self) -> np.ndarray:
        coords = []
        mask = self.valid_mask
        for t in range(mask.shape[0]):
            for plane in range(mask.shape[1]):
                for x in range(self.spec.ell):
                    for y in range(self.spec.m):
                        if mask[t, plane, x, y]:
                            coords.append((t, plane, x, y))
        return np.asarray(coords, dtype=np.float64)

    @property
    def strong_id(self) -> str:
        return stable_array_hash(self.hx, self.hz, self.valid_mask, prefix=f"bb:{self.spec.name}:{self.rounds}:")

    def logical_supports(self, basis: BBTaskBasis) -> np.ndarray:
        if basis == "x":
            return support_mask_from_logicals(self.logicals.logical_z, self.spec.ell, self.spec.m)
        if basis == "z":
            return support_mask_from_logicals(self.logicals.logical_x, self.spec.ell, self.spec.m)
        raise ValueError(f"Unsupported BB task basis {basis!r}")


@dataclass
class BBTensorizer:
    geometry: BBCodeGeometry
    include_valid_channel: bool = True
    detector_sites: Optional[np.ndarray] = None
    basis: BBTaskBasis = "x"

    @property
    def input_channels(self) -> int:
        return 2 if self.include_valid_channel else 1

    def tensorize_syndrome(self, syndrome: np.ndarray, basis: BBTaskBasis) -> np.ndarray:
        syndrome = as_gf2(syndrome)
        if syndrome.ndim != 2 or syndrome.shape[1] != self.geometry.spec.num_checks:
            raise ValueError(
                f"Expected syndrome [B,{self.geometry.spec.num_checks}], got {tuple(syndrome.shape)}"
            )
        batch = syndrome.shape[0]
        t = self.geometry.rounds
        ell = self.geometry.spec.ell
        m = self.geometry.spec.m
        out = np.zeros((batch, self.input_channels, t, 2, ell, m), dtype=np.float32)
        plane = 0 if basis == "x" else 1
        out[:, 0, t - 1, plane] = syndrome.reshape(batch, ell, m).astype(np.float32)
        if self.include_valid_channel:
            out[:, 1] = self.geometry.valid_mask.astype(np.float32)[None]
        return out

    def tensorize_detections(self, dets: np.ndarray) -> np.ndarray:
        if self.detector_sites is None:
            raise ValueError("detector_sites are required for circuit-level BB tensorization")
        dets = np.asarray(dets, dtype=np.bool_)
        if dets.ndim != 2 or dets.shape[1] != len(self.detector_sites):
            raise ValueError(f"Expected detector bits [B,{len(self.detector_sites)}], got {tuple(dets.shape)}")
        batch = dets.shape[0]
        t, planes, ell, m = self.geometry.valid_mask.shape
        out = np.zeros((batch, self.input_channels, t, planes, ell, m), dtype=np.float32)
        sites = self.detector_sites
        out[:, 0, sites[:, 0], sites[:, 1], sites[:, 2], sites[:, 3]] = dets.astype(np.float32)
        if self.include_valid_channel:
            out[:, 1] = self.geometry.valid_mask.astype(np.float32)[None]
        return out

    def tensorize(self, dets: np.ndarray) -> np.ndarray:
        if self.detector_sites is not None:
            return self.tensorize_detections(dets)
        return self.tensorize_syndrome(dets, self.basis)


@dataclass
class BBCodeCapacityTask:
    geometry: BBCodeGeometry
    basis: BBTaskBasis = "x"
    p: float = 0.0055
    seed: int = 1

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.tensorizer = BBTensorizer(self.geometry, basis=self.basis)

    def sample(self, batch_size: int, p: Optional[float] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.p if p is None else float(p)
        errors = (self.rng.random((batch_size, self.geometry.spec.n)) < p).astype(np.uint8)
        if self.basis == "x":
            syndrome = gf2_vector_matmul(errors, self.geometry.hz)
            labels = gf2_vector_matmul(errors, self.geometry.logicals.logical_z)
        elif self.basis == "z":
            syndrome = gf2_vector_matmul(errors, self.geometry.hx)
            labels = gf2_vector_matmul(errors, self.geometry.logicals.logical_x)
        else:
            raise ValueError(f"Unsupported BB task basis {self.basis!r}")
        return syndrome.astype(np.bool_), labels.astype(np.bool_), errors.astype(np.bool_)

    def sample_tensor_batch(self, batch_size: int, p: Optional[float] = None) -> TensorBatch:
        syndrome, labels, _ = self.sample(batch_size, p)
        return TensorBatch(
            inputs=self.tensorizer.tensorize_syndrome(syndrome, self.basis),
            observables=labels.astype(np.float32),
        )


def _idx_to_xy(index: int, m: int) -> tuple[int, int]:
    return divmod(int(index), m)


def _xy_to_idx(x: int, y: int, ell: int, m: int) -> int:
    return (x % ell) * m + (y % m)


def _bb_neighbor_index(spec: BBCodeSpec, check_plane: int, check_index: int, direction: int) -> int:
    x, y = _idx_to_xy(check_index, spec.m)
    if check_plane == 1:
        offsets = [
            (0, spec.a[0], 0),
            (0, 0, spec.a[1]),
            (0, 0, spec.a[2]),
            (1, 0, spec.b[0]),
            (1, spec.b[1], 0),
            (1, spec.b[2], 0),
        ]
        half, dx, dy = offsets[direction]
        return half * spec.num_checks + _xy_to_idx(x + dx, y + dy, spec.ell, spec.m)
    if check_plane == 0:
        offsets = [
            (0, 0, -spec.b[0]),
            (0, -spec.b[1], 0),
            (0, -spec.b[2], 0),
            (1, -spec.a[0], 0),
            (1, 0, -spec.a[1]),
            (1, 0, -spec.a[2]),
        ]
        half, dx, dy = offsets[direction]
        return half * spec.num_checks + _xy_to_idx(x + dx, y + dy, spec.ell, spec.m)
    raise ValueError(f"Unsupported check plane {check_plane}")


def _append_if_targets(circuit: "stim.Circuit", name: str, targets: list[int], arg: Optional[float] = None) -> None:
    if not targets:
        return
    if arg is None:
        circuit.append(name, targets)
    elif arg > 0:
        circuit.append(name, targets, arg)


def _append_cnot_layer(
    circuit: "stim.Circuit",
    pairs: list[tuple[int, int]],
    after_clifford_depolarization: float,
) -> None:
    if not pairs:
        return
    flat = [q for pair in pairs for q in pair]
    circuit.append("CX", flat)
    if after_clifford_depolarization > 0:
        circuit.append("DEPOLARIZE2", flat, after_clifford_depolarization)
    circuit.append("TICK")


def _rec(abs_measurement_index: int, next_measurement_index: int) -> "stim.GateTarget":
    return stim.target_rec(abs_measurement_index - next_measurement_index)


@dataclass
class BBCircuitBuildResult:
    circuit: "stim.Circuit"
    detector_sites: np.ndarray
    valid_mask: np.ndarray


def build_bb_circuit_level_circuit(
    geometry: BBCodeGeometry,
    basis: BBTaskBasis,
    *,
    p: float,
    noise_kwargs: dict[str, float],
) -> BBCircuitBuildResult:
    """Build an auditable Stim BB memory circuit using the public 7-CNOT-round schedule.

    The CNOT ordering matches the schedule published in the Apache-2.0
    ``sbravyi/BivariateBicycleCodes`` repository. This is not claimed to be the
    Cascade paper's private training circuit, but it is a real circuit-level BB
    memory task with detector events and logical observable labels.
    """

    if stim is None:
        raise RuntimeError("stim is required for BB circuit-level data")
    if basis not in ("x", "z"):
        raise ValueError(f"Unsupported BB circuit-level basis {basis!r}")
    spec = geometry.spec
    n2 = spec.num_checks
    n = spec.n
    rounds = max(1, geometry.rounds)
    tensor_rounds = rounds + 1
    data = list(range(n))
    x_checks = list(range(n, n + n2))
    z_checks = list(range(n + n2, n + 2 * n2))
    circuit = stim.Circuit()
    for i in range(n2):
        x, y = _idx_to_xy(i, spec.m)
        circuit.append("QUBIT_COORDS", [data[i]], [float(x), float(y), 0.0])
        circuit.append("QUBIT_COORDS", [data[n2 + i]], [float(x), float(y), 1.0])
        circuit.append("QUBIT_COORDS", [x_checks[i]], [float(x), float(y), 2.0])
        circuit.append("QUBIT_COORDS", [z_checks[i]], [float(x), float(y), 3.0])

    after_clifford = float(noise_kwargs.get("after_clifford_depolarization", p))
    before_data = float(noise_kwargs.get("before_round_data_depolarization", p))
    before_measure = float(noise_kwargs.get("before_measure_flip_probability", p))
    after_reset = float(noise_kwargs.get("after_reset_flip_probability", p))
    if basis == "x":
        circuit.append("R", data)
        _append_if_targets(circuit, "X_ERROR", data, after_reset)
    else:
        circuit.append("RX", data)
        _append_if_targets(circuit, "Z_ERROR", data, after_reset)
    circuit.append("TICK")

    s_x: list[int | str] = ["idle", 1, 4, 3, 5, 0, 2]
    s_z: list[int | str] = [3, 5, 0, 1, 2, 4, "idle"]
    x_measurements: list[list[int]] = []
    z_measurements: list[list[int]] = []
    detector_sites: list[tuple[int, int, int, int]] = []
    valid_mask = np.zeros((tensor_rounds, 2, spec.ell, spec.m), dtype=np.bool_)
    measurement_count = 0

    for r in range(rounds):
        circuit.append("RX", x_checks)
        _append_if_targets(circuit, "Z_ERROR", x_checks, after_reset)
        circuit.append("R", z_checks)
        _append_if_targets(circuit, "X_ERROR", z_checks, after_reset)
        if before_data > 0:
            circuit.append("DEPOLARIZE1", data, before_data)
        circuit.append("TICK")
        for layer in range(7):
            pairs: list[tuple[int, int]] = []
            if s_x[layer] != "idle":
                direction = int(s_x[layer])
                for check_index, ancilla in enumerate(x_checks):
                    pairs.append((ancilla, data[_bb_neighbor_index(spec, 1, check_index, direction)]))
            if s_z[layer] != "idle":
                direction = int(s_z[layer])
                for check_index, ancilla in enumerate(z_checks):
                    pairs.append((data[_bb_neighbor_index(spec, 0, check_index, direction)], ancilla))
            _append_cnot_layer(circuit, pairs, after_clifford)

        _append_if_targets(circuit, "Z_ERROR", x_checks, before_measure)
        x_start = measurement_count
        circuit.append("MX", x_checks)
        measurement_count += n2
        _append_if_targets(circuit, "X_ERROR", z_checks, before_measure)
        z_start = measurement_count
        circuit.append("M", z_checks)
        measurement_count += n2
        current_x = list(range(x_start, x_start + n2))
        current_z = list(range(z_start, z_start + n2))
        x_measurements.append(current_x)
        z_measurements.append(current_z)

        for check_index in range(n2):
            x, y = _idx_to_xy(check_index, spec.m)
            if basis == "z" or r > 0:
                targets = [_rec(current_x[check_index], measurement_count)]
                if r > 0:
                    targets.append(_rec(x_measurements[r - 1][check_index], measurement_count))
                circuit.append("DETECTOR", targets, [float(x), float(y), float(r), 1.0])
                detector_sites.append((r, 1, x, y))
                valid_mask[r, 1, x, y] = True
            if basis == "x" or r > 0:
                targets = [_rec(current_z[check_index], measurement_count)]
                if r > 0:
                    targets.append(_rec(z_measurements[r - 1][check_index], measurement_count))
                circuit.append("DETECTOR", targets, [float(x), float(y), float(r), 0.0])
                detector_sites.append((r, 0, x, y))
                valid_mask[r, 0, x, y] = True
        circuit.append("TICK")

    if basis == "x":
        _append_if_targets(circuit, "X_ERROR", data, before_measure)
        data_start = measurement_count
        circuit.append("M", data)
        measurement_count += n
        data_measurements = list(range(data_start, data_start + n))
        for check_index, row in enumerate(geometry.hz):
            x, y = _idx_to_xy(check_index, spec.m)
            targets = [_rec(data_measurements[q], measurement_count) for q in np.flatnonzero(row)]
            targets.append(_rec(z_measurements[-1][check_index], measurement_count))
            circuit.append("DETECTOR", targets, [float(x), float(y), float(rounds), 0.0])
            detector_sites.append((rounds, 0, x, y))
            valid_mask[rounds, 0, x, y] = True
        for obs_index, logical in enumerate(geometry.logicals.logical_z):
            targets = [_rec(data_measurements[q], measurement_count) for q in np.flatnonzero(logical)]
            circuit.append("OBSERVABLE_INCLUDE", targets, obs_index)
    else:
        _append_if_targets(circuit, "Z_ERROR", data, before_measure)
        data_start = measurement_count
        circuit.append("MX", data)
        measurement_count += n
        data_measurements = list(range(data_start, data_start + n))
        for check_index, row in enumerate(geometry.hx):
            x, y = _idx_to_xy(check_index, spec.m)
            targets = [_rec(data_measurements[q], measurement_count) for q in np.flatnonzero(row)]
            targets.append(_rec(x_measurements[-1][check_index], measurement_count))
            circuit.append("DETECTOR", targets, [float(x), float(y), float(rounds), 1.0])
            detector_sites.append((rounds, 1, x, y))
            valid_mask[rounds, 1, x, y] = True
        for obs_index, logical in enumerate(geometry.logicals.logical_x):
            targets = [_rec(data_measurements[q], measurement_count) for q in np.flatnonzero(logical)]
            circuit.append("OBSERVABLE_INCLUDE", targets, obs_index)

    return BBCircuitBuildResult(
        circuit=circuit,
        detector_sites=np.asarray(detector_sites, dtype=np.int64),
        valid_mask=valid_mask,
    )


@dataclass
class BBCircuitLevelTask:
    """Stim circuit-level BB memory task using an auditable public 7-round schedule.

    Full circuit-level BB support requires an auditable syndrome-extraction schedule
    for the selected Gross/BB code. This implementation uses the public Bravyi
    7-CNOT-round ordering, not private Cascade author circuits or weights.
    """

    geometry: BBCodeGeometry
    basis: BBTaskBasis = "x"
    p: float = 0.0055
    noise: Optional[NoiseConfig] = None
    seed: int = 1

    def __post_init__(self) -> None:
        if stim is None:
            raise RuntimeError("stim is required for BBCircuitLevelTask")
        build = build_bb_circuit_level_circuit(
            self.geometry,
            self.basis,
            p=self.p,
            noise_kwargs=(self.noise.stim_kwargs(self.p) if self.noise is not None else {}),
        )
        self.circuit = build.circuit
        self.geometry = BBCodeGeometry.from_spec(
            self.geometry.spec,
            rounds=build.valid_mask.shape[0],
            valid_mask_override=build.valid_mask,
        )
        self.tensorizer = BBTensorizer(self.geometry, detector_sites=build.detector_sites, basis=self.basis)
        self._circuit_cache: dict[float, object] = {self.p: self.circuit}
        self._tensorizer_cache: dict[float, BBTensorizer] = {self.p: self.tensorizer}
        self._sampler_cache: dict[float, object] = {self.p: self.circuit.compile_detector_sampler(seed=self.seed)}

    def _build_for_p(self, p: float) -> tuple["stim.Circuit", BBTensorizer]:
        build = build_bb_circuit_level_circuit(
            BBCodeGeometry.from_spec(self.geometry.spec, rounds=max(1, self.geometry.rounds - 1)),
            self.basis,
            p=p,
            noise_kwargs=(self.noise.stim_kwargs(p) if self.noise is not None else {}),
        )
        geometry = BBCodeGeometry.from_spec(
            self.geometry.spec,
            rounds=build.valid_mask.shape[0],
            valid_mask_override=build.valid_mask,
        )
        return build.circuit, BBTensorizer(geometry, detector_sites=build.detector_sites, basis=self.basis)

    def _cached_for_p(self, p: float) -> tuple["stim.Circuit", BBTensorizer, object]:
        key = float(p)
        if key not in self._sampler_cache:
            circuit, tensorizer = self._build_for_p(key)
            self._circuit_cache[key] = circuit
            self._tensorizer_cache[key] = tensorizer
            self._sampler_cache[key] = circuit.compile_detector_sampler(seed=self.seed)
        return self._circuit_cache[key], self._tensorizer_cache[key], self._sampler_cache[key]

    def circuit_for_p(self, p: Optional[float] = None) -> "stim.Circuit":
        p = self.p if p is None else float(p)
        circuit, _, _ = self._cached_for_p(p)
        return circuit

    def sample(self, batch_size: int, p: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
        p = self.p if p is None else float(p)
        _, tensorizer, sampler = self._cached_for_p(p)
        dets, obs = sampler.sample(shots=batch_size, separate_observables=True)
        if tensorizer.detector_sites is not None and dets.shape[1] != len(tensorizer.detector_sites):
            raise ValueError("Stim detector count does not match BB detector tensorizer")
        return dets.astype(np.bool_), obs.astype(np.bool_)

    def sample_tensor_batch(self, batch_size: int, p: Optional[float] = None) -> TensorBatch:
        p = self.p if p is None else float(p)
        _, tensorizer, sampler = self._cached_for_p(p)
        dets, obs = sampler.sample(shots=batch_size, separate_observables=True)
        if tensorizer.detector_sites is not None and dets.shape[1] != len(tensorizer.detector_sites):
            raise ValueError("Stim detector count does not match BB detector tensorizer")
        return TensorBatch(tensorizer.tensorize_detections(dets), obs.astype(np.float32))


def bb_check_to_data_edges(spec: BBCodeSpec) -> list[tuple[int, int, int, int]]:
    """Return edges as (check_plane, data_half, dx, dy) from check coord to data coord.

    check_plane 0 corresponds to H_Z checks; plane 1 corresponds to H_X checks.
    data_half 0 is the left block and data_half 1 is the right block.
    """
    edges: list[tuple[int, int, int, int]] = []
    for dx, dy in spec.b_offsets:
        edges.append((0, 0, -dx % spec.ell, -dy % spec.m))
    for dx, dy in spec.a_offsets:
        edges.append((0, 1, -dx % spec.ell, -dy % spec.m))
    for dx, dy in spec.a_offsets:
        edges.append((1, 0, dx % spec.ell, dy % spec.m))
    for dx, dy in spec.b_offsets:
        edges.append((1, 1, dx % spec.ell, dy % spec.m))
    return edges


def signed_delta(dx: int, dy: int, ell: int, m: int) -> tuple[int, int]:
    sx = dx % ell
    sy = dy % m
    if sx > ell // 2:
        sx -= ell
    if sy > m // 2:
        sy -= m
    return sx, sy


def bb_check_to_check_offsets(spec: BBCodeSpec) -> list[tuple[int, int, int, int]]:
    edges = bb_check_to_data_edges(spec)
    offsets: set[tuple[int, int, int, int]] = set()
    for po, data_half_o, dx_o, dy_o in edges:
        for pi, data_half_i, dx_i, dy_i in edges:
            if data_half_o != data_half_i:
                continue
            dx = (dx_o - dx_i) % spec.ell
            dy = (dy_o - dy_i) % spec.m
            sx, sy = signed_delta(dx, dy, spec.ell, spec.m)
            offsets.add((po, pi, sx, sy))
    return sorted(offsets)


def bb_expected_k(spec: BBCodeSpec) -> int:
    hx, hz = bb_css_matrices(spec)
    return spec.n - gf2_rank(hx) - gf2_rank(hz)
