"""CMA-ES tuning of TunablePolicy on windowed rollouts (PLAN.md, M4).

Objective per generation: the mean score of the first `--days` days over scenarios drawn from the tune split
(or several splits with fixed counts, e.g. `--split tune:6 tune_large:2`). Scenarios are drawn with the cold-weighted probabilities (sbx.scenarios.weights), so the plain mean over
the draw is an unbiased estimate of the cold-weighted objective. Every candidate of a generation sees the same
draw (common random numbers): CMA-ES only uses ranks within a generation, so the draw-to-draw shift cancels.
M2 showed 7-day windows rank controllers like full episodes (Spearman 0.964 on close controllers).

Search space: parameters normalized to [0, 1] between their bounds (log scale where marked), starting at the
defaults (or `--init`). State is saved every generation, so re-running the same command resumes.

    python -m sbx.analytical.tune --run r1 --generations 20 --popsize 12 --scenarios 8 --workers 12
    python -m sbx.analytical.tune --run r1 ... --max-hours 7.5   # stop cleanly between generations; same command resumes
    python -m sbx.analytical.tune --run r1 --report          # generation table + best/mean parameters -> results/tune/r1/
    python -m sbx.analytical.tune --run r3 --split tune:6 tune_large:2 --init params.json --sigma 0.05   # mixed draw
    python -m sbx.analytical.tune --run h1 --policy sbx.analytical.controller.hbd_tunable:TunableHBD ...   # another policy class
    python -m sbx.analytical.tune --run h2_cold --policy sbx.analytical.controller.hbd_regime_tune:RegimeColdHBD --regime-filter cold ...
        # one RegimeHBD set: draw only scenarios where that set is active (sbx.scenarios.regime_cold_share)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import importlib

import numpy as np

from sbx import paths

DEFAULT_POLICY = "sbx.analytical.controller.tunable:TunablePolicy"


def load_policy(spec: str):
    """'module:Class' -> (class, PARAMS, DEFAULTS); the module must define PARAMS and DEFAULTS."""
    module, name = spec.split(":", 1)
    mod = importlib.import_module(module)
    return getattr(mod, name), mod.PARAMS, mod.DEFAULTS

STEPS_PER_DAY = 288
OUT = paths.RESULTS / "tune"


# -- parameter encoding ----------------------------------------------------------------------------------------------
def encode(params: dict[str, float], names: list[str], PARAMS: dict) -> np.ndarray:
    x = []
    for k in names:
        s, v = PARAMS[k], params[k]
        x.append((np.log(v) - np.log(s.low)) / (np.log(s.high) - np.log(s.low)) if s.log
                 else (v - s.low) / (s.high - s.low))
    return np.clip(np.array(x), 0.0, 1.0)


def decode(x: np.ndarray, names: list[str], fixed: dict[str, float], PARAMS: dict) -> dict[str, float]:
    p = dict(fixed)
    for k, u in zip(names, np.clip(x, 0.0, 1.0)):
        s = PARAMS[k]
        p[k] = float(np.exp(np.log(s.low) + u * (np.log(s.high) - np.log(s.low))) if s.log
                     else s.low + u * (s.high - s.low))
    return p


# -- evaluation ------------------------------------------------------------------------------------------------------
def score_job(scenario_dir: str, params: dict, steps: int, policy: str = DEFAULT_POLICY) -> float:
    from sbx.env import rollout

    cls = load_policy(policy)[0]
    try:
        summary, _ = rollout(Path(scenario_dir), lambda m, s: cls(m, s, params), paths.KIT, steps)
        return float(summary["score"]) if all(v == 0 for v in summary["sanitizer_fixes"].values()) else 1.0
    except Exception:
        return 1.0  # a crash is the worst possible candidate


def regime_keep(split: str, which: str | None) -> set[str] | None:
    """Scenario dirs of `split` where RegimeHBD's `which` set is active for at least one step (None: no filter)."""
    if which is None:
        return None
    from sbx.analytical.controller.hbd_regime_tune import base_regime
    from sbx.scenarios import load_manifest, regime_cold_share, scenario_dir

    cfg = base_regime()
    kw = {k: float(cfg[k]) for k in ("threshold_c", "hysteresis_k", "tau_hours") if k in cfg}
    keep = set()
    for s in load_manifest()["scenarios"]:
        if s["split"] == split:
            share = regime_cold_share(scenario_dir(s), **kw)
            if (share > 0) if which == "cold" else (share < 1):
                keep.add(str(scenario_dir(s)))
    return keep


def draw_scenarios(rng: np.random.Generator, split: str, k: int, keep: set[str] | None = None) -> list[str]:
    from sbx.scenarios import load_manifest, scenario_dir, weights

    entries = [s for s in load_manifest()["scenarios"] if s["split"] == split]
    if keep is not None:
        entries = [s for s in entries if str(scenario_dir(s)) in keep]
        if len(entries) < k:
            raise SystemExit(f"--regime-filter leaves {len(entries)} scenarios in {split}, fewer than the {k} drawn")
    keys = [f"{s['building']}/{s['weather']}" for s in entries]
    w = weights(keys, {k: s for k, s in zip(keys, entries)})
    pick = rng.choice(len(keys), size=k, replace=False, p=w)
    return [str(scenario_dir(entries[i])) for i in sorted(pick)]


def parse_splits(specs: list[str], default_k: int) -> list[tuple[str, int]]:
    """['tune:6', 'tune_large:2'] -> [('tune', 6), ('tune_large', 2)]; a bare name draws `default_k`."""
    out = []
    for spec in specs:
        name, _, k = spec.partition(":")
        out.append((name, int(k) if k else default_k))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--policy", default=DEFAULT_POLICY,
                    help="module:Class to tune; the module defines PARAMS and DEFAULTS (e.g. sbx.analytical.controller.hbd_tunable:TunableHBD)")
    ap.add_argument("--split", nargs="+", default=["tune"],
                    help="split[:count] ... scenarios drawn per generation from each split (count default: --scenarios)")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--scenarios", type=int, default=8, help="scenarios drawn per generation (per bare --split)")
    ap.add_argument("--popsize", type=int, default=12)
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--sigma", type=float, default=0.15, help="initial step size in normalized units")
    ap.add_argument("--params", nargs="*", default=None, help="parameter names to tune (default: all)")
    ap.add_argument("--init", type=Path, default=None, help="JSON parameters to start from (default: defaults)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop after the last generation that fits in this wall time (resume later with the same command)")
    ap.add_argument("--regime-filter", choices=("mild", "cold"), default=None,
                    help="draw only scenarios where RegimeHBD's mild (cold) set is active; with RegimeMildHBD/RegimeColdHBD")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)

    out = OUT / a.run
    out.mkdir(parents=True, exist_ok=True)
    log_path, state_path = out / "generations.jsonl", out / "state.pkl"
    config_path = out / "config.json"
    if config_path.exists():  # a resumed run keeps the policy and scenario filter it started with
        saved = json.loads(config_path.read_text())
        a.policy = saved.get("policy", DEFAULT_POLICY)
        a.regime_filter = saved.get("regime_filter")
    _, PARAMS, DEFAULTS = load_policy(a.policy)
    if a.report:
        return report(out, DEFAULTS)

    import cma

    start = dict(DEFAULTS)
    if a.init:
        init = json.loads(a.init.read_text())
        start.update(init.get("params", init))
    names = a.params or list(PARAMS)
    if state_path.exists():
        es, rng, names, start = pickle.loads(state_path.read_bytes())
        print(f"resumed {a.run} at generation {es.countiter}")
    else:
        es = cma.CMAEvolutionStrategy(encode(start, names, PARAMS), a.sigma,
                                      {"bounds": [0.0, 1.0], "popsize": a.popsize, "seed": a.seed + 1,
                                       "verbose": -9})
        rng = np.random.default_rng(a.seed)
        (out / "config.json").write_text(json.dumps({**vars(a), "init": str(a.init), "names": names,
                                                     "start": start}, indent=2))
    steps = a.days * STEPS_PER_DAY
    splits = parse_splits(a.split, a.scenarios)
    keeps = {split: regime_keep(split, a.regime_filter) for split, _ in splits}
    if a.regime_filter:
        print("regime filter", a.regime_filter, {s: len(k) for s, k in keeps.items()}, flush=True)

    started, last_gen = time.time(), 0.0
    with ProcessPoolExecutor(a.workers) as pool:
        while es.countiter < a.generations:
            if a.max_hours is not None and (time.time() - started + last_gen) / 3600 > a.max_hours:
                print(f"stopping: another generation (~{last_gen / 60:.0f} min) would exceed --max-hours "
                      f"{a.max_hours}; re-run the same command to continue", flush=True)
                break
            t0 = time.time()
            xs = es.ask()
            # Also score the current mean and the start point on the same draw: tracks progress across generations.
            cands = [decode(x, names, start, PARAMS) for x in xs] + [decode(es.mean, names, start, PARAMS), dict(start)]
            dirs = [d for split, k in splits for d in draw_scenarios(rng, split, k, keeps[split])]
            futs = [[pool.submit(score_job, d, c, steps, a.policy) for d in dirs] for c in cands]
            scores = np.array([[f.result() for f in row] for row in futs])
            if (scores[-1] >= 1.0).any():  # the start point never crashes: the setup is broken, not the candidate
                bad = [d for d, s in zip(dirs, scores[-1]) if s >= 1.0]
                raise SystemExit(f"the start parameters failed on {bad}: check the scenario data (run "
                                 "sbx.evaluate on one of them for the traceback); state not advanced")
            fit = scores.mean(axis=1)
            es.tell(xs, fit[: len(xs)].tolist())
            best = int(np.argmin(fit[: len(xs)]))
            rec = {"generation": es.countiter, "seconds": round(time.time() - t0), "scenarios": dirs,
                   "best": float(fit[best]), "median": float(np.median(fit[: len(xs)])),
                   "mean_candidate": float(fit[-2]), "start": float(fit[-1]),
                   "gain_vs_start": float(1 - fit[-2] / fit[-1]), "sigma": float(es.sigma),
                   "best_params": cands[best], "mean_params": cands[-2]}
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            state_path.write_bytes(pickle.dumps((es, rng, names, start)))
            last_gen = time.time() - t0
            print(f"gen {es.countiter:3d}  best {rec['best']:.5f}  median {rec['median']:.5f}  "
                  f"mean-candidate {rec['mean_candidate']:.5f}  start {rec['start']:.5f}  "
                  f"({rec['gain_vs_start']:+.1%})  sigma {es.sigma:.3f}  {rec['seconds']}s", flush=True)
    report(out, DEFAULTS)


def report(out: Path, DEFAULTS: dict) -> None:
    recs = [json.loads(line) for line in (out / "generations.jsonl").read_text().splitlines()]
    for r in recs:
        print(f"gen {r['generation']:3d}  mean-candidate {r['mean_candidate']:.5f}  start {r['start']:.5f}  "
              f"({r['gain_vs_start']:+.1%})  sigma {r['sigma']:.3f}")
    last = recs[-1]["mean_params"]
    (out / "mean_params.json").write_text(json.dumps({"params": last}, indent=2))
    changed = {k: (DEFAULTS[k], v) for k, v in last.items() if not np.isclose(v, DEFAULTS[k])}
    print(f"\nlatest mean parameters -> {out / 'mean_params.json'}")
    for k, (d, v) in sorted(changed.items()):
        print(f"   {k:28s} {d:12.4f} -> {v:12.4f}")


if __name__ == "__main__":
    main()
