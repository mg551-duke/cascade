from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def ensure_bool_array(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.bool_)


def unpack_bits_little_endian(packed: np.ndarray, num_bits: int) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    bits = np.unpackbits(packed, axis=1, bitorder="little")
    return bits[:, :num_bits].astype(np.bool_, copy=False)


def pack_bits_little_endian(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.ndim != 2:
        raise ValueError("pack_bits_little_endian expects [shots, bits]")
    pad = (-bits.shape[1]) % 8
    if pad:
        bits = np.pad(bits, ((0, 0), (0, pad)), mode="constant")
    return np.packbits(bits, axis=1, bitorder="little")


@dataclass(frozen=True)
class TensorBatch:
    inputs: np.ndarray
    observables: np.ndarray


def flatten_spacetime_mask(mask: np.ndarray) -> np.ndarray:
    return np.asarray(mask, dtype=np.bool_).reshape(-1)

