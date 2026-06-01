from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from .eval import load_model_from_checkpoint
from .tensorize import pack_bits_little_endian, unpack_bits_little_endian
from .train import resolve_device

try:
    import sinter
except Exception:  # pragma: no cover - optional dependency guard
    sinter = None


DecoderBase = sinter.Decoder if sinter is not None else object
CompiledDecoderBase = sinter.CompiledDecoder if sinter is not None else object


def _dem_count(dem: Any, name: str, default: Optional[int] = None) -> int:
    value = getattr(dem, name, None)
    if value is None:
        if default is None:
            raise ValueError(f"Detector error model does not expose {name}")
        return int(default)
    return int(value() if callable(value) else value)


def _tensorizer_num_detectors(tensorizer: Any) -> Optional[int]:
    if tensorizer is None:
        return None
    detector_sites = getattr(tensorizer, "detector_sites", None)
    if detector_sites is not None:
        return int(len(detector_sites))
    geometry = getattr(tensorizer, "geometry", None)
    if geometry is not None and hasattr(geometry, "num_detectors"):
        return int(geometry.num_detectors)
    return None


def _model_num_observables(model: torch.nn.Module) -> Optional[int]:
    value = getattr(model, "num_observables", None)
    if value is None:
        return None
    return int(value() if callable(value) else value)


class CascadeSinterDecoder(DecoderBase):
    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        model: Optional[torch.nn.Module] = None,
        tensorizer: Any = None,
        num_observables: Optional[int] = None,
        batch_size: int = 4096,
        device: str = "auto",
        use_ema: bool = True,
    ):
        if sinter is not None:
            super().__init__()
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None
        self.model = model
        self.tensorizer = tensorizer
        self.num_observables = num_observables
        self.batch_size = int(batch_size)
        self.device = device
        self.use_ema = use_ema

    def compile_decoder_for_dem(self, *, dem: Any):
        num_detectors = _dem_count(dem, "num_detectors")
        dem_num_observables = _dem_count(dem, "num_observables", self.num_observables)
        num_observables = dem_num_observables
        model = self.model
        tensorizer = self.tensorizer
        device = resolve_device(self.device)
        if self.checkpoint_path is not None:
            _, source, model, _ = load_model_from_checkpoint(self.checkpoint_path, device, use_ema=self.use_ema)
            tensorizer = source.tensorizer
            num_observables = _model_num_observables(model) or dem_num_observables
        if model is not None:
            if tensorizer is None or not hasattr(tensorizer, "tensorize"):
                raise ValueError("A tensorizer with tensorize(dets) is required for model-backed sinter decoding")
            expected_detectors = _tensorizer_num_detectors(tensorizer)
            if expected_detectors is None:
                raise ValueError("Could not infer detector count from model-backed sinter tensorizer")
            if expected_detectors != num_detectors:
                raise ValueError(
                    "Detector error model detector count does not match tensorizer: "
                    f"{num_detectors} != {expected_detectors}"
                )
            model_observables = _model_num_observables(model)
            if model_observables is not None:
                num_observables = model_observables
            if num_observables != dem_num_observables:
                raise ValueError(
                    "Detector error model observable count does not match model: "
                    f"{dem_num_observables} != {num_observables}"
                )
            model = model.to(device)
            model.eval()
        return CascadeCompiledDecoder(
            model=model,
            tensorizer=tensorizer,
            num_detectors=num_detectors,
            num_observables=num_observables,
            batch_size=self.batch_size,
            device=device,
        )


@dataclass
class CascadeCompiledDecoder(CompiledDecoderBase):
    model: Optional[torch.nn.Module]
    tensorizer: Any
    num_detectors: int
    num_observables: int
    batch_size: int
    device: torch.device

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        dets = unpack_bits_little_endian(bit_packed_detection_event_data, self.num_detectors)
        shots = dets.shape[0]
        if self.model is None:
            return np.zeros((shots, (self.num_observables + 7) // 8), dtype=np.uint8)
        if self.tensorizer is None or not hasattr(self.tensorizer, "tensorize"):
            raise ValueError("A tensorizer with tensorize(dets) is required for model-backed sinter decoding")
        preds = []
        with torch.no_grad():
            for start in range(0, shots, self.batch_size):
                chunk = dets[start : start + self.batch_size]
                x_np = self.tensorizer.tensorize(chunk)
                x = torch.from_numpy(x_np).to(device=self.device, dtype=torch.float32)
                if x.ndim == 5:
                    x = x.contiguous(memory_format=torch.channels_last_3d)
                logits = self.model(x)
                preds.append((logits.detach().cpu().numpy() > 0).astype(np.uint8))
        bits = np.concatenate(preds, axis=0) if preds else np.zeros((0, self.num_observables), dtype=np.uint8)
        return pack_bits_little_endian(bits)
