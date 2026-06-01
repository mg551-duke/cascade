import torch

from qldpc_bench.decoders.cascade.config import CascadeExperimentConfig, CascadeModelConfig, NoiseConfig
from qldpc_bench.decoders.cascade.profile import parse_args, profile_checkpoint
from qldpc_bench.decoders.cascade.train import train


class _FakeCompiledModule(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self._orig_mod = module

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


def _profile_config(output_dir):
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=3,
            hidden_dim=8,
            depth=1,
            data_mode="surface_stim",
        ),
        noise=NoiseConfig(model="circuit_depolarizing", p=0.002),
    )
    cfg.train.total_steps = 1
    cfg.train.batch_size = 4
    cfg.train.bootstrap_steps = 1
    cfg.train.anneal_steps = 1
    cfg.train.output_dir = str(output_dir)
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True
    return cfg


def test_profile_cli_accepts_dtype_and_torch_compile():
    args = parse_args(
        [
            "--checkpoint",
            "model.pt",
            "--dtype",
            "bf16",
            "--torch-compile",
            "--batch-sizes",
            "1,2",
        ]
    )
    assert args.dtype == "bf16"
    assert args.torch_compile is True
    assert args.batch_sizes == "1,2"


def test_profile_reports_compile_dtype_macs_and_activation_memory(tmp_path, monkeypatch):
    def fake_compile(module):
        return _FakeCompiledModule(module)

    monkeypatch.setattr(torch, "compile", fake_compile, raising=False)
    checkpoint = train(_profile_config(tmp_path / "profile"))

    rows = profile_checkpoint(
        checkpoint,
        batch_sizes=[1],
        repeats=1,
        warmup=0,
        device="cpu",
        dtype="fp32",
        use_torch_compile=True,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["dtype"] == "fp32"
    assert row["torch_compile"] is True
    assert row["macs_per_batch"] > 0
    assert row["macs_per_sample"] > 0
    assert row["profiled_activation_elements"] > 0
    assert row["activation_memory_bytes"] == row["profiled_activation_elements"] * 4
