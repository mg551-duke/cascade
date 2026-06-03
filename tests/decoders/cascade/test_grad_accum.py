import json

import torch

from qldpc_bench.decoders.cascade.bb import BBCodeCapacityTask, BBCodeGeometry
from qldpc_bench.decoders.cascade.config import (
    CascadeExperimentConfig,
    CascadeModelConfig,
    EvalConfig,
    NoiseConfig,
    TrainConfig,
)
from qldpc_bench.decoders.cascade.model import CascadeNet
from qldpc_bench.decoders.cascade.train import train


def _tiny_model_cfg() -> CascadeModelConfig:
    return CascadeModelConfig(
        code_family="bb",
        distance=6,
        rounds=1,
        hidden_dim=8,
        depth=2,
        input_channels=2,
        bb_spec="bb72",
        data_mode="bb_code_capacity",
        task_basis="x",
        parameterization="standard",
    )


def test_grad_accumulation_matches_full_batch_gradient_in_eval_mode():
    """Accumulating micro-batch grads (each loss / accum) equals the full-batch
    gradient. Evaluated in eval() so BatchNorm uses fixed running stats and the
    only batch dependence is the per-sample loss mean, isolating the
    accumulation math (train-mode BN normalizes per micro-batch by design)."""
    geom = BBCodeGeometry.from_spec("bb72", rounds=1)
    task = BBCodeCapacityTask(geometry=geom, basis="x", p=0.08, seed=3)
    batch = task.sample_tensor_batch(8, p=0.08)
    x = torch.from_numpy(batch.inputs)
    y = torch.from_numpy(batch.observables)

    torch.manual_seed(7)
    model = CascadeNet(_tiny_model_cfg(), geom)
    model.eval()
    loss_fn = torch.nn.functional.binary_cross_entropy_with_logits

    model.zero_grad(set_to_none=True)
    loss_fn(model(x), y).backward()
    full = {k: v.grad.clone() for k, v in model.named_parameters() if v.grad is not None}

    accum = 2
    half = x.shape[0] // accum
    model.zero_grad(set_to_none=True)
    for i in range(accum):
        xb = x[i * half : (i + 1) * half]
        yb = y[i * half : (i + 1) * half]
        (loss_fn(model(xb), yb) / accum).backward()
    acc = {k: v.grad.clone() for k, v in model.named_parameters() if v.grad is not None}

    assert set(full) == set(acc)
    for k in full:
        assert torch.allclose(full[k], acc[k], atol=1e-6, rtol=1e-5), k


def test_grad_checkpoint_matches_plain_gradients_in_train_mode():
    """Gradient checkpointing trades memory for recompute; in train mode BN uses
    input-determined batch statistics, so backward gradients must match the plain
    forward exactly (only running-stat buffers double-update, which is benign)."""
    geom = BBCodeGeometry.from_spec("bb72", rounds=1)
    task = BBCodeCapacityTask(geometry=geom, basis="x", p=0.08, seed=5)
    batch = task.sample_tensor_batch(8, p=0.08)
    x = torch.from_numpy(batch.inputs)
    y = torch.from_numpy(batch.observables)
    loss_fn = torch.nn.functional.binary_cross_entropy_with_logits

    plain_cfg = _tiny_model_cfg()
    ckpt_cfg = _tiny_model_cfg()
    ckpt_cfg.grad_checkpoint = True

    torch.manual_seed(7)
    plain = CascadeNet(plain_cfg, geom).train()
    ckpt = CascadeNet(ckpt_cfg, geom).train()
    ckpt.load_state_dict(plain.state_dict())

    plain.zero_grad(set_to_none=True)
    loss_fn(plain(x), y).backward()
    g_plain = {k: v.grad.clone() for k, v in plain.named_parameters() if v.grad is not None}

    ckpt.zero_grad(set_to_none=True)
    loss_fn(ckpt(x), y).backward()
    g_ckpt = {k: v.grad.clone() for k, v in ckpt.named_parameters() if v.grad is not None}

    assert set(g_plain) == set(g_ckpt)
    for k in g_plain:
        assert torch.allclose(g_plain[k], g_ckpt[k], atol=1e-5, rtol=1e-4), k


def test_train_runs_with_gradient_accumulation(tmp_path):
    train_cfg = TrainConfig(
        target_p=0.08,
        bootstrap_p=0.08,
        bootstrap_steps=0,
        anneal_steps=0,
        total_steps=2,
        batch_size=4,
        grad_accum_steps=2,
        warmup_steps=1,
        cosine_steps=2,
        checkpoint_every=100,
        log_every=1,
        output_dir=str(tmp_path / "run"),
        device="cpu",
        use_adamw_fallback=True,
        num_data_workers=0,
    )
    cfg = CascadeExperimentConfig(
        model=_tiny_model_cfg(),
        noise=NoiseConfig(model="data_depolarizing", p=0.08),
        train=train_cfg,
        eval=EvalConfig(p_values=[0.08], max_shots=8, max_errors=8, batch_size=4),
        name="grad_accum_test",
    )
    ckpt = train(cfg)
    assert ckpt.exists()

    state = torch.load(ckpt, map_location="cpu")
    assert state["config"]["train"]["grad_accum_steps"] == 2

    logs = [
        json.loads(line)
        for line in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()
        if line.strip()
    ]
    step_logs = [r for r in logs if "effective_batch" in r]
    assert step_logs, "expected step logs to record effective_batch"
    assert step_logs[0]["effective_batch"] == 8
    assert step_logs[0]["grad_accum_steps"] == 2
