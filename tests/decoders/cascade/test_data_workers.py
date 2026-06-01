import torch

from qldpc_bench.decoders.cascade.config import CascadeExperimentConfig, CascadeModelConfig, NoiseConfig
from qldpc_bench.decoders.cascade.data import CascadeBatchProvider, build_data_source
from qldpc_bench.decoders.cascade.train import train


def _worker_config(output_dir=None) -> CascadeExperimentConfig:
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="bb",
            distance=6,
            rounds=1,
            hidden_dim=8,
            depth=1,
            bb_spec="bb72",
            task_basis="x",
            data_mode="bb_code_capacity",
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.01),
    )
    cfg.train.total_steps = 1
    cfg.train.batch_size = 2
    cfg.train.output_dir = str(output_dir) if output_dir is not None else "runs/data_worker_test"
    cfg.train.checkpoint_every = 1000
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True
    cfg.train.num_data_workers = 2
    cfg.train.warmup_steps = 1
    return cfg


def test_batch_provider_prefetches_worker_batches_in_requested_order():
    cfg = _worker_config()
    source = build_data_source(cfg)

    with CascadeBatchProvider(cfg, source) as batches:
        batches.prefetch(10, 3, p=0.01)
        batches.prefetch(11, 3, p=0.02)
        first = batches.get(10)
        second = batches.get(11)

    assert first.inputs.shape[0] == 3
    assert first.observables.shape == (3, source.geometry.num_observables)
    assert second.inputs.shape[0] == 3
    assert second.observables.shape == (3, source.geometry.num_observables)


def test_train_uses_data_workers_and_records_resolved_config(tmp_path):
    cfg = _worker_config(tmp_path)

    checkpoint = train(cfg)
    state = torch.load(checkpoint, map_location="cpu")

    assert state["step"] == 1
    assert state["config"]["train"]["num_data_workers"] == 2
