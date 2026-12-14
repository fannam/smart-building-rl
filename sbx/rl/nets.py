"""Shared per-zone residual network: any number of zones, one set of weights.

Each zone is encoded from its own features plus the building's; a mean over zones gives the building context. The
zone head reads (zone code, context), the building head and the critic read (context, building features). Both
heads' last layers start at zero, so a fresh network outputs mean 0 = the base controller exactly.
"""
from __future__ import annotations

import torch
from torch import nn

from sbx.rl.residual import GLOBAL_FEATURES, GLOBAL_OUT, ZONE_FEATURES, ZONE_OUT


def _mlp(i: int, h: int, o: int, zero_last: bool = False) -> nn.Sequential:
    last = nn.Linear(h, o)
    if zero_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), last)


class ResidualNet(nn.Module):
    def __init__(self, width: int = 64, log_std: float = -1.2):
        super().__init__()
        self.width = width
        self.zone_enc = _mlp(ZONE_FEATURES + GLOBAL_FEATURES, width, width)
        self.zone_head = _mlp(2 * width, width, ZONE_OUT, zero_last=True)
        self.glob_head = _mlp(width + GLOBAL_FEATURES, width, GLOBAL_OUT, zero_last=True)
        self.critic = _mlp(width + GLOBAL_FEATURES, width, 1)
        self.zone_log_std = nn.Parameter(torch.full((ZONE_OUT,), log_std))
        self.glob_log_std = nn.Parameter(torch.full((GLOBAL_OUT,), log_std))

    def forward(self, zf: torch.Tensor, gf: torch.Tensor):
        """zf [B, nz, Fz], gf [B, Fg] -> zone mean [B, nz, 2], building mean [B, 3], value [B]."""
        nz = zf.shape[1]
        g_rep = gf[:, None, :].expand(-1, nz, -1)
        code = torch.tanh(self.zone_enc(torch.cat([zf, g_rep], dim=-1)))
        ctx = code.mean(dim=1)
        zone_mu = self.zone_head(torch.cat([code, ctx[:, None, :].expand(-1, nz, -1)], dim=-1))
        head_in = torch.cat([ctx, gf], dim=-1)
        return zone_mu, self.glob_head(head_in), self.critic(head_in).squeeze(-1)

    def log_prob(self, zone_mu, glob_mu, zone_u, glob_u) -> torch.Tensor:
        """Joint Gaussian log-probability of raw (unclipped) actions, summed over zones and outputs. [B]"""
        zd = torch.distributions.Normal(zone_mu, self.zone_log_std.exp())
        gd = torch.distributions.Normal(glob_mu, self.glob_log_std.exp())
        return zd.log_prob(zone_u).sum(dim=(1, 2)) + gd.log_prob(glob_u).sum(dim=1)

    def entropy_per_dim(self) -> torch.Tensor:
        return torch.cat([self.zone_log_std, self.glob_log_std]).mean() + 0.5 * (1.0 + torch.log(torch.tensor(2 * torch.pi)))


def save(path, net: ResidualNet, extra: dict) -> None:
    torch.save({"state": net.state_dict(), "width": net.width, **extra}, path)


def load(path) -> tuple[ResidualNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = ResidualNet(width=ck["width"])
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck
