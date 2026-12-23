"""LoRA helpers for the GraphBAN ligand/protein BAN projections."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.nn.utils import parametrize, remove_weight_norm


class LoRAWeight(nn.Module):
    def __init__(self, out_features: int, in_features: int, rank: int, alpha: float):
        super().__init__()
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scale = float(alpha) / rank
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + (self.lora_B @ self.lora_A) * self.scale


def inject_graphban_lora(model: nn.Module, rank: int, alpha: float, dropout: float) -> list[str]:
    del dropout
    injected = []
    for branch_name in ("v_net", "q_net"):
        branch = getattr(model.bcn, branch_name)
        for child_name, module in branch.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            try:
                remove_weight_norm(module)
            except ValueError:
                pass
            lora = LoRAWeight(
                module.out_features, module.in_features, rank, alpha
            ).to(device=module.weight.device, dtype=module.weight.dtype)
            parametrize.register_parametrization(
                module,
                "weight",
                lora,
            )
            injected.append(f"bcn.{branch_name}.{child_name}".rstrip("."))
    if not injected:
        raise RuntimeError("No GraphBAN BAN input projections received LoRA.")
    return injected


def configure_lora_head(model: nn.Module, rank: int, alpha: float, dropout: float) -> list[str]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    injected = inject_graphban_lora(model, rank, alpha, dropout)
    for parameter in model.mlp_classifier.parameters():
        parameter.requires_grad = True
    return injected


def trainable_summary(model: nn.Module) -> tuple[int, int, float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable, trainable / total
