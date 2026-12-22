"""One learned decision per evening on top of p23: a contextual bandit instead of per-step PPO.

Why (PLAN.md, "Approach B"): per-step exploration noise cost 12-67% of p12's score while the best lever moves it by a
fraction of a percent, so PPO only learned to defend itself against its own noise. The simulator is deterministic, so
an arm can instead be compared with the base controller on the same day of the same building: no noise at all.

An arm is one building-level residual (hot water, comfort weight, lead; sbx/rl/residual.py) held for a day. The day runs
from one decision (DECIDE_H hours before the start of comfort, working days only) to the next. The learner predicts each
arm's relative gain from what the controller knows at the decision, and takes the best arm if that gain is positive.

    python -m sbx.rl.daily collect --out results/rl/daily1 --split tune --max-scenarios 24 --workers 5
    python -m sbx.rl.daily fit --out results/rl/daily1      # leave-one-building-out gain, then model.json on all data
    python -m sbx.rl.daily check --out results/rl/daily1 --split val --workers 14      # model.json against p23

Zero residual = p23 exactly (tests/test_rl_daily.py).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from sbx import paths  # noqa: E402
from sbx.analytical.controller.hbd_warmup import WarmupHBD  # noqa: E402
from sbx.rl.residual import GLOBAL_OUT, ZONE_OUT, ResidualMixin  # noqa: E402

P23 = paths.RESULTS / "m105_cold" / "params" / "obsH.json"
STEPS = 1308                      # Sunday 06:05 to Thursday 19:00: four whole working days
ARMS = {                          # (hot water, comfort weight, lead), each in [-1, 1]
    "base": (0.0, 0.0, 0.0),
    "lead-1": (0.0, 0.0, -1.0), "lead-.5": (0.0, 0.0, -0.5), "lead+.5": (0.0, 0.0, 0.5), "lead+1": (0.0, 0.0, 1.0),
    "comfort-.5": (0.0, -0.5, 0.0), "water+1": (1.0, 0.0, 0.0),
}


class DailyResidual(ResidualMixin, WarmupHBD):
    """p23 with one residual per working day. params["daily"]: {"arm": [3 numbers]}, {"model": {...}} or absent (p23)."""
    DECIDE_H = 11.0

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.daily = params.pop("daily", None) or {}
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.night, self.calls, self.decisions = False, 0, []

    def _choose(self, x):
        if "arm" in self.daily:
            return self.daily["arm"]
        m = self.daily.get("model")
        if not m:
            return ARMS["base"]
        gain = predict(m, x[None])[0]
        best = int(np.argmax(gain))
        return m["arms"][best] if gain[best] > float(m.get("threshold", 0.0)) else ARMS["base"]

    def _decide_day(self, obs):
        hour, day = self._clock(obs)
        now = obs[self.now_col] > 0.5 if self.now_col is not None else self.day_start <= hour < self.day_end
        night = bool(not now and self._hours_to_start(hour, day) <= self.DECIDE_H)
        if night and not self.night:
            x = self.features(obs)[1]
            arm = tuple(float(v) for v in self._choose(x))
            self.decisions.append({"step": self.calls, "x": x.tolist(), "arm": arm})
            self.rl_action = (np.zeros((self.nz, ZONE_OUT)), np.array(arm)) if any(arm) else None
        self.night = night

    def get_action(self, obs):
        try:
            self._decide_day(np.asarray(obs, dtype=float).reshape(-1))
        except Exception:
            self.rl_action = None     # this day runs as plain p23
        self.calls += 1
        return super().get_action(obs)


# ---------------------------------------------------------------------------------------------------- learner
def fit(X, G, W, arms, alpha=10.0, threshold=0.0) -> dict:
    """Weighted ridge regression of each arm's relative gain (%, [n, arms]) on the standardized context."""
    mu, sd = np.average(X, axis=0, weights=W), X.std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Z, w = (X - mu) / sd, W / W.mean()
    icpt = np.average(G, axis=0, weights=W)
    A = Z.T @ (Z * w[:, None]) + alpha * np.eye(X.shape[1])
    coef = np.linalg.solve(A, Z.T @ ((G - icpt) * w[:, None]))
    return {"mu": mu.tolist(), "sd": sd.tolist(), "coef": coef.tolist(), "icpt": icpt.tolist(),
            "arms": [list(a) for a in arms], "threshold": threshold}


def predict(m, X):
    z = np.clip((np.asarray(X, dtype=float) - np.array(m["mu"])) / np.array(m["sd"]), -4.0, 4.0)
    return z @ np.array(m["coef"]) + np.array(m["icpt"])


def plain(L, pick) -> float:
    """Plain gain (%) of taking column pick[i] (0 = base) on day i. L: losses [n, 1 + arms]."""
    return 100.0 * (1.0 - L[np.arange(len(L)), pick].sum() / L[:, 0].sum())


def cross_validate(X, L, groups, arms, alpha=10.0, threshold=0.0, clip=10.0) -> dict:
    """Learned choice, and the best fixed arm, on buildings left out of the fit."""
    G = np.clip(100.0 * (1.0 - L[:, 1:] / L[:, :1]), -clip, clip)
    learned, fixed = np.zeros(len(L), int), np.zeros(len(L), int)
    for g in np.unique(groups):
        out = groups == g
        p = predict(fit(X[~out], G[~out], L[~out, 0], arms, alpha, threshold), X[out])
        learned[out] = np.where(p.max(axis=1) > threshold, 1 + p.argmax(axis=1), 0)
        fixed[out] = int(np.argmin(L[~out].sum(axis=0)))
    return {"learned": plain(L, learned), "fixed": plain(L, fixed), "oracle": plain(L, L.argmin(axis=1)),
            "pick": learned, "arms": {i + 1: plain(L, np.full(len(L), i + 1)) for i in range(L.shape[1] - 1)}}


# ---------------------------------------------------------------------------------------------------- data
def _job(scenario: str, daily: dict, out: str, steps: int | None) -> str | None:
    from sbx.env import rollout

    try:
        params, made = json.loads(P23.read_text())["params"], []

        def make(meta, spec):
            made.append(DailyResidual(meta, spec, {**params, "daily": daily}))
            return made[0]
        summary, arr = rollout(Path(scenario), make, paths.KIT, steps)
        d = made[0].decisions
        with open(out + ".tmp", "wb") as f:
            np.savez_compressed(f, loss=-arr[0], step=[v["step"] for v in d], x=[v["x"] for v in d],
                                arm=[v["arm"] for v in d], fixes=sum(summary["sanitizer_fixes"].values()),
                                guarded=made[0].stats.get("guarded_steps", 0))
        os.replace(out + ".tmp", out)
    except Exception:
        import traceback
        return f"{scenario} {daily}: {traceback.format_exc()}"
    return None


def _star(job):
    return _job(*job)


def run_jobs(jobs, workers) -> None:
    todo = [j for j in jobs if not Path(j[2]).exists()]
    print(f"{len(todo)} of {len(jobs)} rollouts to run", flush=True)
    if not todo:
        return
    # Not ProcessPoolExecutor(max_tasks_per_child=...): on Python 3.12 it hung once every worker had been retired.
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=8) as pool:
        for i, err in enumerate(pool.imap_unordered(_star, todo), 1):
            if err or i % 10 == 0:
                print(err or f"{i}/{len(todo)}", flush=True)


def load_days(out: Path, arms=None):
    """X [n, features], L [n, arms] (summed loss per whole day, base first), building of each day."""
    names = list(arms or ARMS)
    X, L, groups = [], [], []
    for f in sorted((out / "base").glob("*.npz")):
        files = [out / a / f.name for a in names]
        if not all(p.exists() for p in files):
            continue
        z = [np.load(p) for p in files]
        cut = np.append(z[0]["step"], len(z[0]["loss"]))
        if cut[-1] - cut[-2] < 200:          # the last day was cut short
            cut = cut[:-1]
        for a, b, x in zip(cut[:-1], cut[1:], z[0]["x"]):
            X.append(x)
            L.append([float(v["loss"][a:b].sum()) for v in z])
            groups.append(f.name.split("__")[0])
    return np.array(X), np.array(L), np.array(groups)


def report(root: Path) -> None:
    """Whole rollouts of the learned policy against p23."""
    rows = []
    for f in sorted((root / "model").glob("*.npz")):
        if (root / "base" / f.name).exists():
            b, m = np.load(root / "base" / f.name), np.load(f)
            rows.append((f.stem, b["loss"].sum(), m["loss"].sum(), int(np.any(m["arm"] != 0, axis=1).sum()), int(m["fixes"])))
    base, ours = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    gain = 100.0 * (1.0 - ours / base)
    print(f"{len(rows)} scenarios: plain {100 * (1 - ours.sum() / base.sum()):+.2f}%, mean {gain.mean():+.2f}%, "
          f"better/worse {(gain > .02).sum()}/{(gain < -.02).sum()}, worst {gain.min():+.2f}%, sanitizer fixes {sum(r[4] for r in rows)}")
    for r, g in sorted(zip(rows, gain), key=lambda v: v[1]):
        print(f"  {g:+6.2f}%  {r[3]} days changed  {r[0]}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["collect", "fit", "check"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="tune")
    ap.add_argument("--max-scenarios", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=10.0)
    a = ap.parse_args(argv)
    if a.cmd in ("collect", "check"):
        from sbx.scenarios import scenario_info, split_dirs, weights

        dirs = split_dirs(a.split)
        keys = [paths.scenario_key(d) for d in dirs]
        n = min(a.max_scenarios, len(dirs))
        pick = np.random.default_rng(a.seed).choice(len(dirs), n, replace=False, p=weights(keys, scenario_info()))
        jobs, todo, root = [], ARMS, a.out
        if a.cmd == "check":
            todo, root = {"base": ARMS["base"], "model": None}, a.out / f"check_{a.split}"
            model = json.loads((a.out / "model.json").read_text())
        for i in pick:                       # scenario by scenario, so a stopped run still leaves complete ones
            for name, arm in todo.items():
                (root / name).mkdir(parents=True, exist_ok=True)
                jobs.append((str(dirs[i]), {"model": model} if name == "model" else {"arm": arm},
                             str((root / name / (keys[i].replace("/", "__") + ".npz")).resolve()), a.steps))
        run_jobs(jobs, a.workers)
        if a.cmd == "check":
            report(root)
        return
    X, L, groups = load_days(a.out)
    names, arms = list(ARMS)[1:], list(ARMS.values())[1:]
    r = cross_validate(X, L, groups, arms, a.alpha)
    print(f"{len(X)} days, {len(set(groups))} buildings. Plain gain over p23:")
    print("  each arm every day : " + ", ".join(f"{names[i - 1]} {g:+.2f}%" for i, g in r["arms"].items()))
    print(f"  best arm each day, known afterwards (ceiling): {r['oracle']:+.2f}%")
    print(f"  on unseen buildings: learned {r['learned']:+.2f}%, best fixed arm {r['fixed']:+.2f}%")
    print("  learned choices    : " + ", ".join(f"{(['base'] + names)[i]} {int((r['pick'] == i).sum())}" for i in np.unique(r["pick"])))
    G = np.clip(100.0 * (1.0 - L[:, 1:] / L[:, :1]), -10.0, 10.0)
    (a.out / "model.json").write_text(json.dumps(fit(X, G, L[:, 0], arms, a.alpha)))


if __name__ == "__main__":
    main()
