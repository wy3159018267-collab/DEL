"""LoRA helpers for HitScreen co-attention projections."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class LoRAWeight(nn.Module):
    def __init__(self, out_features: int, in_features: int, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scale = float(alpha) / rank
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        # Weight parametrization cannot apply activation dropout directly.
        # Dropout is retained as configuration metadata; model activation
        # dropout remains active in the surrounding attention block.
        return weight + (self.lora_B @ self.lora_A) * self.scale


def inject_hitscreen_lora(model: nn.Module, rank: int, alpha: float, dropout: float) -> list[str]:
    injected = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not (name.endswith("linear_q") or name.endswith("linear_v")):
            continue
        lora = LoRAWeight(
            module.out_features, module.in_features, rank, alpha, dropout
        ).to(device=module.weight.device, dtype=module.weight.dtype)
        parametrize.register_parametrization(
            module,
            "weight",
            lora,
        )
        injected.append(name)
    if not injected:
        raise RuntimeError("No HitScreen Q/V projection layers received LoRA.")
    return injected


def configure_lora_head(model: nn.Module, rank: int, alpha: float, dropout: float) -> list[str]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    injected = inject_hitscreen_lora(model, rank, alpha, dropout)
    for parameter in model.mlp_classifier.parameters():
        parameter.requires_grad = True
    return injected


def trainable_summary(model: nn.Module) -> tuple[int, int, float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable, trainable / total
