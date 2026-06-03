"""Forward-hook capture of Cascade residual-block activations.

The extractor registers hooks on each residual block (to capture the incoming
hidden state ``h^(ell-1)`` and the block's additive update ``delta``), on each
block's geometry convolution (to capture the bottleneck pre-convolution state
``z_conv_in`` and the convolution output), and on the readout (to capture the
final hidden state ``h^(L)``).

Hooks never modify tensors, so the model's outputs are unchanged.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
from torch import nn


class BlockActivationCapture:
    """Capture per-block activations during a single forward pass.

    Usage::

        with BlockActivationCapture(model) as cap:
            logits = model(x)
        hidden = cap.layer_hidden_states()   # [h^0, ..., h^L]
        deltas = cap.block_deltas()          # [delta^1, ..., delta^L]
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.blocks: List[nn.Module] = list(getattr(model, "blocks", []))
        self.num_blocks = len(self.blocks)
        self._block_inputs: Dict[int, torch.Tensor] = {}
        self._block_outputs: Dict[int, torch.Tensor] = {}
        self._conv_inputs: Dict[int, torch.Tensor] = {}
        self._conv_outputs: Dict[int, torch.Tensor] = {}
        self._final_hidden: Optional[torch.Tensor] = None
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self.missing: List[str] = []

    # -- hook factories ---------------------------------------------------- #
    def _block_hook(self, index: int):
        def hook(_module, inputs, output):
            if inputs:
                self._block_inputs[index] = inputs[0].detach()
            self._block_outputs[index] = output.detach()

        return hook

    def _conv_pre_hook(self, index: int):
        def hook(_module, inputs):
            if inputs:
                self._conv_inputs[index] = inputs[0].detach()

        return hook

    def _conv_hook(self, index: int):
        def hook(_module, _inputs, output):
            self._conv_outputs[index] = output.detach()

        return hook

    def _readout_pre_hook(self):
        def hook(_module, inputs):
            if inputs:
                self._final_hidden = inputs[0].detach()

        return hook

    # -- context management ------------------------------------------------ #
    def __enter__(self) -> "BlockActivationCapture":
        for i, block in enumerate(self.blocks):
            self._handles.append(block.register_forward_hook(self._block_hook(i)))
            conv = getattr(block, "conv", None)
            if conv is not None:
                self._handles.append(conv.register_forward_pre_hook(self._conv_pre_hook(i)))
                self._handles.append(conv.register_forward_hook(self._conv_hook(i)))
            else:
                self.missing.append(f"block_{i}.conv")
        readout = getattr(self.model, "readout", None)
        if readout is not None:
            self._handles.append(readout.register_forward_pre_hook(self._readout_pre_hook()))
        else:
            self.missing.append("readout")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.remove()

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    # -- accessors --------------------------------------------------------- #
    def layer_hidden_states(self) -> List[torch.Tensor]:
        """Return ``[h^0, h^1, ..., h^L]`` (length ``num_blocks + 1``).

        ``h^ell`` for ``ell < L`` is the input to block ``ell``; ``h^L`` is the
        readout input (falls back to ``h^(L-1) + delta^L`` if the readout hook
        was unavailable).
        """
        states: List[torch.Tensor] = []
        for i in range(self.num_blocks):
            if i in self._block_inputs:
                states.append(self._block_inputs[i])
            else:
                self.missing.append(f"block_{i}.input")
        if self._final_hidden is not None:
            states.append(self._final_hidden)
        elif self.num_blocks - 1 in self._block_inputs and self.num_blocks - 1 in self._block_outputs:
            scale = float(getattr(self.model, "residual_scale", 1.0))
            states.append(
                self._block_inputs[self.num_blocks - 1]
                + self._block_outputs[self.num_blocks - 1] * scale
            )
        return states

    def block_deltas(self) -> List[Optional[torch.Tensor]]:
        """Return ``[None, delta^1, ..., delta^L]`` aligned with layer indices."""
        deltas: List[Optional[torch.Tensor]] = [None]
        for i in range(self.num_blocks):
            deltas.append(self._block_outputs.get(i))
        return deltas

    def conv_inputs(self) -> List[Optional[torch.Tensor]]:
        return [None] + [self._conv_inputs.get(i) for i in range(self.num_blocks)]

    def conv_outputs(self) -> List[Optional[torch.Tensor]]:
        return [None] + [self._conv_outputs.get(i) for i in range(self.num_blocks)]
