import torch

from qldpc_bench.decoders.cascade.bb import BBCodeCapacityTask, BBCodeGeometry
from qldpc_bench.decoders.cascade.config import CascadeModelConfig
from qldpc_bench.decoders.cascade.model import CascadeNet


def test_training_smoke_overfits_tiny_fixed_batch():
    torch.manual_seed(1)
    geom = BBCodeGeometry.from_spec("bb72", rounds=1)
    task = BBCodeCapacityTask(geometry=geom, basis="x", p=0.08, seed=1)
    batch = task.sample_tensor_batch(16, p=0.08)
    x = torch.from_numpy(batch.inputs)
    y = torch.from_numpy(batch.observables)
    cfg = CascadeModelConfig(
        code_family="bb",
        distance=6,
        rounds=1,
        hidden_dim=8,
        depth=1,
        input_channels=2,
        bb_spec="bb72",
        data_mode="bb_code_capacity",
        task_basis="x",
    )
    model = CascadeNet(cfg, geom)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]

