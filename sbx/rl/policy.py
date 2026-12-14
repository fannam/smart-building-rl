"""Deterministic (mean-action) residual policy for `sbx.evaluate`.

    python -m sbx.evaluate --policies "sbx.rl.policy:RLPolicy@results/rl/<run>/eval_<step>.json" --split val ...

The json is {"params": {"checkpoint": "<path to .pt>"}}; the checkpoint carries the base controller's params.
"""
from __future__ import annotations

import torch

from sbx.rl.nets import load
from sbx.rl.residual import ResidualHBD

torch.set_num_threads(1)


class RLPolicy(ResidualHBD):
    def __init__(self, meta, spec, params=None):
        net, ck = load(params["checkpoint"])
        self.net = net
        super().__init__(meta, spec, ck["base_params"])

    def get_action(self, obs):
        try:
            zf, gf = self.features(obs)
            with torch.no_grad():
                zm, gm, _ = self.net(torch.from_numpy(zf)[None], torch.from_numpy(gf)[None])
            self.rl_action = (zm[0].numpy().astype(float), gm[0].numpy().astype(float))
        except Exception:
            self.rl_action = None  # fall back to the base controller for this step
        return super().get_action(obs)


def write_eval_json(path, checkpoint) -> None:
    import json
    from pathlib import Path

    Path(path).write_text(json.dumps({"params": {"checkpoint": str(Path(checkpoint).resolve())}}, indent=1))

