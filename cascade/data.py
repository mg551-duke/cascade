from __future__ import annotations

import multiprocessing as mp
import queue
import traceback
from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol

import numpy as np

from .bb import BBCodeCapacityTask, BBCircuitLevelTask, BBCodeGeometry, BBTensorizer
from .config import CascadeExperimentConfig, config_from_dict
from .surface import SurfaceDetectorGeometry, SurfaceStimTask, SurfaceTensorizer
from .surface_code_capacity import SurfaceCodeCapacityTask
from .tensorize import TensorBatch


class CascadeDataSource(Protocol):
    geometry: object
    tensorizer: object

    def sample_tensor_batch(self, batch_size: int, p: float | None = None) -> TensorBatch:
        ...

    def provenance(self, p: float | None = None) -> dict:
        ...


@dataclass
class SurfaceDataSource:
    task: SurfaceStimTask
    tensorizer: SurfaceTensorizer

    @property
    def geometry(self) -> SurfaceDetectorGeometry:
        return self.tensorizer.geometry

    def sample_tensor_batch(self, batch_size: int, p: float | None = None) -> TensorBatch:
        dets, obs = self.task.sample(batch_size, p)
        return TensorBatch(self.tensorizer.tensorize(dets), obs.astype(np.float32))

    def provenance(self, p: float | None = None) -> dict:
        circuit = self.task.circuit(p)
        circuit_text = str(circuit)
        return {
            "kind": "surface_stim",
            "memory_basis": self.task.memory_basis,
            "distance": self.task.distance,
            "rounds": self.task.rounds,
            "noise_model": self.task.noise.model,
            "stim_noise_kwargs": self.task.noise.stim_kwargs(p),
            "p": self.task.noise.p if p is None else float(p),
            "stim_circuit_sha256": sha256(circuit_text.encode("utf-8")).hexdigest(),
            "stim_num_detectors": circuit.num_detectors,
            "stim_num_observables": circuit.num_observables,
        }


@dataclass
class SurfaceCodeCapacityDataSource:
    task: SurfaceCodeCapacityTask

    @property
    def geometry(self) -> SurfaceDetectorGeometry:
        return self.task.geometry

    @property
    def tensorizer(self) -> SurfaceTensorizer:
        return self.task.make_tensorizer()

    def sample_tensor_batch(self, batch_size: int, p: float | None = None) -> TensorBatch:
        return self.task.sample_tensor_batch(batch_size, p)

    def provenance(self, p: float | None = None) -> dict:
        code = self.task.code
        return {
            "kind": "surface_code_capacity",
            "memory_basis": self.task.memory_basis,
            "distance": self.task.distance,
            "rounds": 1,
            "noise_model": "code_capacity_iid",
            "p": self.task.noise.p if p is None else float(p),
            "hx_shape": list(code.hx.shape),
            "hz_shape": list(code.hz.shape),
            "hx_sha256": sha256(code.hx.tobytes()).hexdigest(),
            "hz_sha256": sha256(code.hz.tobytes()).hexdigest(),
            "num_data": self.task.num_data,
        }


@dataclass
class BBCodeCapacityDataSource:
    task: BBCodeCapacityTask | BBCircuitLevelTask

    @property
    def geometry(self) -> BBCodeGeometry:
        return self.task.geometry

    @property
    def tensorizer(self) -> BBTensorizer:
        return self.task.tensorizer

    def sample_tensor_batch(self, batch_size: int, p: float | None = None) -> TensorBatch:
        return self.task.sample_tensor_batch(batch_size, p)

    def provenance(self, p: float | None = None) -> dict:
        if isinstance(self.task, BBCircuitLevelTask):
            circuit = self.task.circuit_for_p(p)
            circuit_text = str(circuit)
            return {
                "kind": "bb_circuit_level_stim",
                "bb_spec": self.geometry.spec.name,
                "basis": self.task.basis,
                "rounds": self.geometry.rounds,
                "noise_model": self.task.noise.model if self.task.noise is not None else None,
                "stim_noise_kwargs": self.task.noise.stim_kwargs(p)
                if self.task.noise is not None
                else {},
                "p": self.task.p if p is None else float(p),
                "stim_circuit_sha256": sha256(circuit_text.encode("utf-8")).hexdigest(),
                "stim_num_detectors": circuit.num_detectors,
                "stim_num_observables": circuit.num_observables,
                "schedule": "public_bravyi_7_cnot_round",
            }
        return {
            "kind": "bb_code_capacity",
            "bb_spec": self.geometry.spec.name,
            "basis": self.task.basis,
            "rounds": self.geometry.rounds,
            "noise_model": "data_depolarizing",
            "p": self.task.p if p is None else float(p),
            "hx_shape": list(self.geometry.hx.shape),
            "hz_shape": list(self.geometry.hz.shape),
            "hx_sha256": sha256(self.geometry.hx.tobytes()).hexdigest(),
            "hz_sha256": sha256(self.geometry.hz.tobytes()).hexdigest(),
        }


def build_data_source(config: CascadeExperimentConfig) -> CascadeDataSource:
    model = config.model
    if model.code_family == "surface":
        if model.data_mode == "surface_code_capacity":
            cc_task = SurfaceCodeCapacityTask(
                distance=int(model.distance or 3),
                memory_basis=model.task_basis,
                noise=config.noise,
                seed=config.train.seed,
            )
            cc_tensorizer = cc_task.make_tensorizer(config.train.target_p)
            config.model.input_channels = cc_tensorizer.input_channels
            config.model.num_observables = cc_task.geometry.num_observables
            return SurfaceCodeCapacityDataSource(task=cc_task)
        task = SurfaceStimTask(
            distance=int(model.distance or 3),
            rounds=model.rounds,
            memory_basis=model.task_basis,
            noise=config.noise,
            seed=config.train.seed,
        )
        tensorizer = task.make_tensorizer(config.train.target_p)
        config.model.input_channels = tensorizer.input_channels
        config.model.num_observables = tensorizer.geometry.num_observables
        return SurfaceDataSource(task=task, tensorizer=tensorizer)
    if model.code_family == "bb":
        geometry = BBCodeGeometry.from_spec(model.bb_spec or "bb144_gross", rounds=max(1, model.rounds))
        config.model.input_channels = 2
        config.model.num_observables = geometry.num_observables
        if model.data_mode == "bb_code_capacity":
            task = BBCodeCapacityTask(
                geometry=geometry,
                basis=model.task_basis,
                p=config.noise.p,
                seed=config.train.seed,
            )
            return BBCodeCapacityDataSource(task=task)
        if model.data_mode == "bb_circuit_level":
            task = BBCircuitLevelTask(
                geometry=geometry,
                basis=model.task_basis,
                p=config.noise.p,
                noise=config.noise,
                seed=config.train.seed,
            )
            config.model.input_channels = task.tensorizer.input_channels
            config.model.num_observables = task.geometry.num_observables
            return BBCodeCapacityDataSource(task=task)
        raise ValueError(f"Unsupported BB data mode {model.data_mode!r}")
    raise ValueError(f"Unsupported code family {model.code_family!r}")


def _data_worker_main(config_dict: dict, worker_id: int, request_queue, result_queue) -> None:
    try:
        config = config_from_dict(config_dict)
        config.train.seed = int(config.train.seed) + 1_000_003 * (worker_id + 1)
        source = build_data_source(config)
    except BaseException:
        result_queue.put(("error", -1, traceback.format_exc()))
        return

    while True:
        item = request_queue.get()
        if item is None:
            return
        request_id, batch_size, p = item
        try:
            batch = source.sample_tensor_batch(int(batch_size), p=None if p is None else float(p))
        except BaseException:
            result_queue.put(("error", int(request_id), traceback.format_exc()))
            return
        result_queue.put(("ok", int(request_id), batch))


class CascadeBatchProvider:
    """Inline or multiprocessing-backed training batch provider."""

    def __init__(self, config: CascadeExperimentConfig, source: CascadeDataSource):
        self.source = source
        self.num_workers = max(0, int(config.train.num_data_workers))
        self.prefetch_depth = max(1, 2 * self.num_workers)
        self._config_dict = config.to_dict()
        self._ctx = None
        self._request_queue = None
        self._result_queue = None
        self._workers: list[mp.Process] = []
        self._stash: dict[int, TensorBatch] = {}
        self._pending: set[int] = set()

    @property
    def is_prefetching(self) -> bool:
        return self.num_workers > 0

    def __enter__(self) -> "CascadeBatchProvider":
        if self.num_workers <= 0:
            return self
        self._ctx = mp.get_context("spawn")
        self._request_queue = self._ctx.Queue(maxsize=self.prefetch_depth)
        self._result_queue = self._ctx.Queue(maxsize=self.prefetch_depth)
        self._workers = [
            self._ctx.Process(
                target=_data_worker_main,
                args=(self._config_dict, worker_id, self._request_queue, self._result_queue),
                daemon=True,
            )
            for worker_id in range(self.num_workers)
        ]
        for worker in self._workers:
            worker.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._request_queue is not None:
            for _ in self._workers:
                try:
                    self._request_queue.put_nowait(None)
                except Exception:
                    break
        for worker in self._workers:
            worker.join(timeout=2.0)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=2.0)
        self._workers = []
        self._pending.clear()
        self._stash.clear()

    def sample_tensor_batch(self, batch_size: int, p: float | None = None) -> TensorBatch:
        if not self.is_prefetching:
            return self.source.sample_tensor_batch(batch_size, p=p)
        self.prefetch(0, batch_size, p)
        return self.get(0)

    def prefetch(self, request_id: int, batch_size: int, p: float | None = None) -> None:
        if not self.is_prefetching:
            raise RuntimeError("prefetch is only available when num_data_workers > 0")
        if self._request_queue is None:
            raise RuntimeError("CascadeBatchProvider must be entered before prefetching")
        request_id = int(request_id)
        if request_id in self._pending or request_id in self._stash:
            raise ValueError(f"Duplicate batch request id {request_id}")
        self._request_queue.put((request_id, int(batch_size), p))
        self._pending.add(request_id)

    def get(self, request_id: int) -> TensorBatch:
        if not self.is_prefetching:
            raise RuntimeError("get is only available when num_data_workers > 0")
        if self._result_queue is None:
            raise RuntimeError("CascadeBatchProvider must be entered before reading batches")
        request_id = int(request_id)
        while request_id not in self._stash:
            try:
                status, received_id, payload = self._result_queue.get(timeout=5.0)
            except queue.Empty:
                self._raise_if_worker_failed()
                continue
            received_id = int(received_id)
            if status == "error":
                self.close()
                raise RuntimeError(f"Cascade data worker failed for request {received_id}:\n{payload}")
            if status != "ok":
                self.close()
                raise RuntimeError(f"Cascade data worker returned unknown status {status!r}")
            self._stash[received_id] = payload
            self._pending.discard(received_id)
        batch = self._stash.pop(request_id)
        self._pending.discard(request_id)
        return batch

    def _raise_if_worker_failed(self) -> None:
        failed = [worker.exitcode for worker in self._workers if worker.exitcode not in (None, 0)]
        if failed:
            self.close()
            raise RuntimeError(f"Cascade data worker exited unexpectedly with codes {failed}")
