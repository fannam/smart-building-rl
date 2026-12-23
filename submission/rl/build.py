"""Build the Kaggle submission for an RL checkpoint: p12's source + the residual + the weights, NumPy only.

    python -m submission.rl.build --checkpoint results/rl/<run>/ckpt_<steps>.pt [--out results/probes/<name>]

Writes <out>/inference.py and <out>/notebook.ipynb (default: submission/rl/). Test exactly what is submitted with
`python -m sbx.evaluate --policies submission.rl.inference:SafePolicy ...`. If the network fails on a step, the
controller runs that step as plain p12; the sanitizer and last-action fallback are those of the analytical builds.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import io
import json
from pathlib import Path

import numpy as np

from sbx import env as sbx_env
from sbx.rl import residual
from submission.analytical import build as base

HERE = Path(__file__).resolve().parent
RESIDUAL_START = "ZONE_FEATURES = 12"

POLICY = '''
class ResidualNetNumpy:
    """Forward pass of sbx/rl/nets.py:ResidualNet (mean action only, no critic)."""

    def __init__(self, blob):
        with np.load(io.BytesIO(base64.b64decode(blob)), allow_pickle=False) as f:
            self.w = {k: f[k] for k in f.files}

    def _mlp(self, name, x):
        for i in (0, 2, 4):
            x = x @ self.w[f"{name}.{i}.weight"].T + self.w[f"{name}.{i}.bias"]
            if i < 4:
                x = np.tanh(x)
        return x

    def __call__(self, zf, gf):
        n = len(zf)
        code = np.tanh(self._mlp("zone_enc", np.concatenate([zf, np.tile(gf, (n, 1))], axis=1)))
        ctx = code.mean(axis=0)
        zone = self._mlp("zone_head", np.concatenate([code, np.tile(ctx, (n, 1))], axis=1))
        return zone, self._mlp("glob_head", np.concatenate([ctx, gf]))


class RLTunedPolicy(ResidualHBD):
    def __init__(self, building_meta_data, action_spec=None):
        self.net = ResidualNetNumpy(WEIGHTS_B64)
        self.network_errors = 0
        super().__init__(building_meta_data, action_spec, {**REGIME_PARAMS, "tracker": TRACKER})

    def get_action(self, obs):
        try:
            zone, glob = self.net(*self.features(obs))
            if not (np.isfinite(zone).all() and np.isfinite(glob).all()):
                raise ValueError("non-finite network output")
            self.rl_action = (zone.astype(float), glob.astype(float))
        except Exception:
            self.network_errors += 1
            self.rl_action = None  # this step runs as plain p12
        return super().get_action(obs)
'''


def weights_blob(state: dict) -> str:
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: np.asarray(v, dtype=np.float32) for k, v in state.items()
                                if not k.startswith("critic") and not k.endswith("log_std")})
    return base64.b64encode(buf.getvalue()).decode()


def build_inference(checkpoint: Path) -> str:
    import torch

    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = dict(ck["base_params"])
    tracker = cfg.pop("tracker")
    src = inspect.getsource(residual)
    assert src.count(RESIDUAL_START) == 1, "residual.py layout changed"
    bar = "# " + "-" * 111
    return (base._regime_source(cfg, None, tracker) + "\n\n"
            f"{bar}\n# Learned residual (ours): sbx/rl/. A small network trained offline by reinforcement learning shifts the\n"
            f"# controller's own targets; weights are frozen here.\n{bar}\nimport base64  # noqa: E402\nimport io  # noqa: E402\n\n"
            f"{src[src.index(RESIDUAL_START):].rstrip()}\n\n\nWEIGHTS_B64 = {weights_blob(ck['state'])!r}\n\n{POLICY}"
            + base.WRAPPER.format(sanitizer=inspect.getsource(sbx_env.Sanitizer).rstrip(), controller="RLTunedPolicy"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args(argv)
    code = build_inference(a.checkpoint)
    sha = hashlib.sha256(code.encode()).hexdigest()
    header = ("# Smart Buildings submission: reinforcement-learned residual on a heat-balance controller\n\n"
              "The base controller is the public notebook *Smart Buildings: Heat-Balance Dispatch + Thermal Occupancy "
              "Sensing* written by another competitor, embedded unmodified. Ours: the tuned weather regimes, the "
              "per-zone occupancy tracker, the learned residual (`ResidualHBD`, trained offline, weights embedded and "
              f"frozen), the sanitizer and the fallback wrapper.\n\nInference code SHA256: `{sha}`.")
    nb = {"cells": [base.cell("markdown", header), base.cell("code", base.SETUP_CELL), base.cell("code", code),
                    base.cell("code", base.SERVER_CELL)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "inference.py").write_text(code)
    (a.out / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
    print(f"inference.py {len(code)} chars, sha256 {sha[:16]}…  -> {a.out / 'notebook.ipynb'}")


if __name__ == "__main__":
    main()
