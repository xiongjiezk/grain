import torch
from torch import nn


class UniformSelector(nn.Module):
    def forward(self, ctx, tau, training):
        return ctx.new_full(ctx.shape[:2], 1.0 / ctx.size(1))


class StaticSelector(nn.Module):
    def __init__(self, num_scales):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(num_scales))

    def forward(self, ctx, tau, training):
        weights = torch.softmax(self.logits / max(tau, 1e-2), dim=-1)
        return weights.to(ctx.dtype).unsqueeze(0).expand(ctx.size(0), -1)


class NoNoiseSelector(nn.Module):
    def __init__(self, original):
        super().__init__()
        # Reuse the exact initialized MLP; do not consume additional random numbers.
        self.mlp = original.mlp

    def forward(self, ctx, tau, training):
        return torch.softmax(self.mlp(ctx).squeeze(-1) / max(tau, 1e-2), dim=-1)
