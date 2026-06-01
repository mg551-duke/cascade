from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn

from .config import TrainConfig
from .model import mup_width_lr_scale


@torch.no_grad()
def clip_grad_norm_finite(parameters: Iterable[torch.nn.Parameter], max_norm: float, eps: float = 1e-6) -> float:
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return 0.0
    total_sq = 0.0
    has_nonfinite = False
    for param in params:
        grad = param.grad.detach()
        if not torch.isfinite(grad).all():
            has_nonfinite = True
            continue
        norm = torch.linalg.vector_norm(grad.double()).item()
        total_sq += norm * norm
    total_norm = math.sqrt(total_sq)
    if has_nonfinite:
        return float("inf")
    if total_norm > max_norm:
        scale = max_norm / (total_norm + eps)
        for param in params:
            param.grad.mul_(scale)
    return float(total_norm)


@torch.no_grad()
def zeropower_via_newtonschulz5(update: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    original_shape = update.shape
    mat = update.reshape(update.shape[0], -1).float()
    transposed = False
    if mat.shape[0] > mat.shape[1]:
        mat = mat.T
        transposed = True
    mat = mat / (mat.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = mat @ mat.T
        mat = a * mat + (b * gram + c * (gram @ gram)) @ mat
    if transposed:
        mat = mat.T
    return mat.reshape(original_shape).to(dtype=update.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-3,
        momentum: float = 0.95,
        weight_decay: float = 3e-3,
        nesterov: bool = True,
    ):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            momentum = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if wd:
                    p.mul_(1.0 - lr * wd)
                grad = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)
                update = grad.add(buf, alpha=momentum) if group["nesterov"] else buf
                if update.ndim >= 2:
                    update = zeropower_via_newtonschulz5(update)
                p.add_(update, alpha=-lr)
        return loss


class Lion(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 2e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 3e-3,
    ):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if wd:
                    p.mul_(1.0 - lr * wd)
                grad = p.grad
                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p)
                exp_avg = state["exp_avg"]
                update = exp_avg.mul(beta1).add(grad, alpha=1.0 - beta1)
                p.add_(update.sign(), alpha=-lr)
                exp_avg.mul_(beta2).add_(grad, alpha=1.0 - beta2)
        return loss


@dataclass
class CombinedMuonLion:
    muon: torch.optim.Optimizer
    lion: torch.optim.Optimizer
    base_lr_muon: float
    base_lr_lion: float

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.lion.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.muon.step()
        self.lion.step()

    @property
    def param_groups(self):
        return self.muon.param_groups + self.lion.param_groups

    def state_dict(self) -> dict:
        return {"muon": self.muon.state_dict(), "lion": self.lion.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.muon.load_state_dict(state["muon"])
        self.lion.load_state_dict(state["lion"])


class _NoOpOptimizer(torch.optim.Optimizer):
    def __init__(self):
        super().__init__([torch.nn.Parameter(torch.zeros(()))], {"lr": 0.0})

    def zero_grad(self, set_to_none: bool = True) -> None:  # pragma: no cover - trivial
        return None

    def step(self, closure=None):  # pragma: no cover - trivial
        return None


def split_muon_lion_named_parameters(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    muon_params: list[tuple[str, nn.Parameter]] = []
    lion_params: list[tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        is_readout = "readout" in lname or ".head." in lname
        is_norm_bias_or_embedding = (
            "norm" in lname or "bn" in lname or "embedding" in lname or lname.endswith("bias")
        )
        if param.ndim >= 2 and not is_readout and not is_norm_bias_or_embedding:
            muon_params.append((name, param))
        else:
            lion_params.append((name, param))
    return muon_params, lion_params


def split_muon_lion_parameters(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    muon_params, lion_params = split_muon_lion_named_parameters(model)
    return [param for _, param in muon_params], [param for _, param in lion_params]


def mup_learning_rate_scale(model: nn.Module, name: str, param: nn.Parameter) -> float:
    config = getattr(model, "config", None)
    if config is None or getattr(config, "parameterization", "standard") != "mup":
        return 1.0
    if param.ndim < 2:
        return 1.0
    lname = name.lower()
    if lname.startswith("input.") or "embedding" in lname:
        return 1.0
    if ".head.2." in lname:
        return 1.0
    return mup_width_lr_scale(config)


def parameter_groups_with_lr_scale(
    model: nn.Module,
    named_params: list[tuple[str, nn.Parameter]],
    base_lr: float,
) -> list[dict]:
    grouped: OrderedDict[float, list[nn.Parameter]] = OrderedDict()
    for name, param in named_params:
        scale = float(mup_learning_rate_scale(model, name, param))
        grouped.setdefault(scale, []).append(param)
    return [
        {
            "params": params,
            "lr": base_lr * scale,
            "base_lr": base_lr * scale,
            "cascade_lr_scale": scale,
        }
        for scale, params in grouped.items()
        if params
    ]


def build_optimizer(model: nn.Module, train: TrainConfig) -> torch.optim.Optimizer | CombinedMuonLion:
    muon_named_params, lion_named_params = split_muon_lion_named_parameters(model)
    if train.use_adamw_fallback:
        all_named_params = muon_named_params + lion_named_params
        groups = parameter_groups_with_lr_scale(model, all_named_params, train.lr_lion)
        return torch.optim.AdamW(groups, lr=train.lr_lion, weight_decay=train.weight_decay)
    muon_groups = parameter_groups_with_lr_scale(model, muon_named_params, train.lr_muon)
    lion_groups = parameter_groups_with_lr_scale(model, lion_named_params, train.lr_lion)
    muon = Muon(muon_groups, lr=train.lr_muon, weight_decay=train.weight_decay) if muon_groups else _NoOpOptimizer()
    lion = Lion(lion_groups, lr=train.lr_lion, weight_decay=train.weight_decay) if lion_groups else _NoOpOptimizer()
    return CombinedMuonLion(muon=muon, lion=lion, base_lr_muon=train.lr_muon, base_lr_lion=train.lr_lion)


class CascadeLRScheduler:
    def __init__(self, optimizer: torch.optim.Optimizer | CombinedMuonLion, train: TrainConfig):
        self.optimizer = optimizer
        self.train = train
        self.step_num = 0

    def _factor(self, step: int) -> float:
        if self.train.warmup_steps > 0 and step <= self.train.warmup_steps:
            return step / self.train.warmup_steps
        progress = min(max((step - self.train.warmup_steps) / max(1, self.train.cosine_steps), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.train.final_lr_fraction + (1.0 - self.train.final_lr_fraction) * cosine

    def step(self) -> None:
        self.step_num += 1
        factor = self._factor(self.step_num)
        if isinstance(self.optimizer, CombinedMuonLion):
            for group in self.optimizer.muon.param_groups:
                group["lr"] = group.get("base_lr", self.optimizer.base_lr_muon) * factor
            for group in self.optimizer.lion.param_groups:
                group["lr"] = group.get("base_lr", self.optimizer.base_lr_lion) * factor
        else:
            for group in self.optimizer.param_groups:
                group["lr"] = group.get("base_lr", self.train.lr_lion) * factor

    def get_last_lr(self) -> list[float]:
        if isinstance(self.optimizer, CombinedMuonLion):
            return [g["lr"] for g in self.optimizer.muon.param_groups + self.optimizer.lion.param_groups]
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {"step_num": self.step_num}

    def load_state_dict(self, state: dict) -> None:
        self.step_num = int(state.get("step_num", 0))
