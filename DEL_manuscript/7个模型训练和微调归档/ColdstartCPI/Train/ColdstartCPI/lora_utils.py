"""LoRA helpers for ColdstartCPI Transformer Q/V projections."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class LoRAQVinProjection(nn.Module):
    def __init__(self, embed_dim: int, rank: int, alpha: float):
        super().__init__()
        self.q_A = nn.Parameter(torch.empty(rank, embed_dim))
        self.q_B = nn.Parameter(torch.zeros(embed_dim, rank))
        self.v_A = nn.Parameter(torch.empty(rank, embed_dim))
        self.v_B = nn.Parameter(torch.zeros(embed_dim, rank))
        self.scale = float(alpha) / rank
        nn.init.kaiming_uniform_(self.q_A, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_A, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        embed_dim = weight.shape[1]
        delta_q = (self.q_B @ self.q_A) * self.scale
        delta_k = torch.zeros_like(delta_q)
        delta_v = (self.v_B @ self.v_A) * self.scale
        delta = torch.cat((delta_q, delta_k, delta_v), dim=0)
        if delta.shape != (3 * embed_dim, embed_dim):
            raise RuntimeError(f"Unexpected QKV delta shape: {delta.shape}")
        return weight + delta


def inject_coldstart_lora(model: nn.Module, rank: int, alpha: float, dropout: float) -> list[str]:
    del dropout
    attention = model.Interacting_Layer.self_attn
    embed_dim = attention.embed_dim
    lora = LoRAQVinProjection(embed_dim, rank, alpha).to(
        device=attention.in_proj_weight.device,
        dtype=attention.in_proj_weight.dtype,
    )
    parametrize.register_parametrization(
        attention,
        "in_proj_weight",
        lora,
    )
    return ["Interacting_Layer.self_attn.in_proj_weight[Q,V]"]


def configure_lora_head(model: nn.Module, rank: int, alpha: float, dropout: float) -> list[str]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    injected = inject_coldstart_lora(model, rank, alpha, dropout)
    for parameter in model.predict_layer.parameters():
        parameter.requires_grad = True
    return injected
