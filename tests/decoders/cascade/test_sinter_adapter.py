import pickle

import numpy as np
import pytest
import torch

from qldpc_bench.decoders.cascade.bb import BBCircuitLevelTask, BBCodeGeometry
from qldpc_bench.decoders.cascade.config import CascadeExperimentConfig, CascadeModelConfig, NoiseConfig
from qldpc_bench.decoders.cascade.data import build_data_source
from qldpc_bench.decoders.cascade.model import CascadeNet
from qldpc_bench.decoders.cascade.sinter_adapter import CascadeSinterDecoder
from qldpc_bench.decoders.cascade.surface import SurfaceStimTask
from qldpc_bench.decoders.cascade.tensorize import pack_bits_little_endian


class DummyDem:
    num_detectors = 10
    num_observables = 3


def test_sinter_adapter_zero_model_bit_packed_shape_and_determinism():
    det_bits = np.random.default_rng(1).integers(0, 2, size=(7, 10), dtype=np.uint8)
    packed = pack_bits_little_endian(det_bits)
    decoder = CascadeSinterDecoder(num_observables=3, batch_size=4)
    restored = pickle.loads(pickle.dumps(decoder))
    compiled = restored.compile_decoder_for_dem(dem=DummyDem())
    out1 = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    out2 = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    assert out1.dtype == np.uint8
    assert out1.shape == (7, 1)
    assert np.array_equal(out1, out2)


def test_sinter_adapter_model_backed_bb_circuit_tensorizer_handles_uneven_batches():
    pytest.importorskip("stim")
    torch.manual_seed(5)
    task = BBCircuitLevelTask(
        BBCodeGeometry.from_spec("bb72", rounds=1),
        basis="x",
        p=0.0,
        noise=NoiseConfig(p=0.0),
        seed=5,
    )
    cfg = CascadeModelConfig(
        code_family="bb",
        distance=6,
        rounds=task.geometry.rounds,
        hidden_dim=4,
        depth=1,
        input_channels=task.tensorizer.input_channels,
        bb_spec="bb72",
        data_mode="bb_circuit_level",
        task_basis="x",
        bb_readout_scatter="fixed",
    )
    model = CascadeNet(cfg, task.geometry)
    det_bits = np.random.default_rng(2).integers(0, 2, size=(5, task.circuit.num_detectors), dtype=np.uint8)
    packed = pack_bits_little_endian(det_bits)

    decoder = CascadeSinterDecoder(
        model=model,
        tensorizer=task.tensorizer,
        num_observables=task.geometry.num_observables,
        batch_size=2,
        device="cpu",
    )
    compiled = decoder.compile_decoder_for_dem(
        dem=type(
            "DummyBBDEM",
            (),
            {"num_detectors": task.circuit.num_detectors, "num_observables": task.geometry.num_observables},
        )()
    )
    out1 = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    out2 = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)

    assert out1.dtype == np.uint8
    assert out1.shape == (5, 2)
    assert np.array_equal(out1, out2)


def test_sinter_adapter_checkpoint_backed_surface_decoder_pickles_and_validates_dem(tmp_path):
    pytest.importorskip("stim")
    torch.manual_seed(11)
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=3,
            hidden_dim=4,
            depth=1,
            task_basis="z",
            data_mode="surface_stim",
        ),
        noise=NoiseConfig(p=0.001),
    )
    cfg.train.seed = 11
    source = build_data_source(cfg)
    model = CascadeNet(cfg.model, source.geometry)
    checkpoint = tmp_path / "surface_checkpoint.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict()}, checkpoint)

    task = SurfaceStimTask(distance=3, rounds=3, memory_basis="z", noise=NoiseConfig(p=0.001), seed=11)
    dem = task.circuit(0.001).detector_error_model()
    det_bits = np.random.default_rng(11).integers(0, 2, size=(5, dem.num_detectors), dtype=np.uint8)
    packed = pack_bits_little_endian(det_bits)
    decoder = CascadeSinterDecoder(checkpoint_path=checkpoint, batch_size=2, device="cpu", use_ema=False)
    restored = pickle.loads(pickle.dumps(decoder))
    compiled = restored.compile_decoder_for_dem(dem=dem)

    out1 = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    out2 = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)

    assert out1.dtype == np.uint8
    assert out1.shape == (5, 1)
    assert np.array_equal(out1, out2)

    bad_dem = type(
        "BadSurfaceDEM",
        (),
        {"num_detectors": dem.num_detectors + 1, "num_observables": dem.num_observables},
    )()
    with pytest.raises(ValueError, match="detector count"):
        restored.compile_decoder_for_dem(dem=bad_dem)
