"""Probes of the residual's action space around p12, on tune scenarios (run before any long training).

    python -m sbx.rl.probe --run probe1 --workers 16

- noise: p12 plus zero-mean Gaussian residuals, by std and by how long each draw is held. Exploration is only usable
  if it barely raises p12's cost (per-step noise of 0.3 doubled it and spoiled run long1, PLAN.md Dec 15).
- const: p12 plus a constant offset on one output, both signs: is there anything to gain, and in which weather?
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from sbx import paths  # noqa: E402

P12 = paths.RESULTS / "m6_regime" / "params" / "tracked_mht5_m10.json"
OUTPUTS = ("zone_low", "zone_high", "hot_water", "comfort", "lead")


def run(key: str, name: str, cfg: dict, steps: int, trace_dir: str) -> dict:
    from sbx.env import Sanitizer, load_env
    from sbx.rl.residual import ResidualHBD
    from sbx.scenarios import SCENARIOS

    env, meta, spec = load_env(SCENARIOS / key, paths.KIT)
    obs, _ = env.reset()
    pol = ResidualHBD(meta, spec, json.loads(P12.read_text())["params"])
    san, rng = Sanitizer(spec), np.random.default_rng(0)
    const = np.array([cfg.get(o, 0.0) for o in OUTPUTS])
    std, hold = cfg.get("std", 0.0), cfg.get("hold", 1)
    total, n, trace = 0.0, 0, []
    zone = glob = None
    for t in range(steps):
        if t % hold == 0:
            zone = const[:2] + std * rng.normal(size=(pol.nz, 2))
            glob = const[2:] + std * rng.normal(size=3)
        pol.rl_action = (zone, glob)
        obs, reward, term, trunc, _ = env.step(san(pol.get_action(obs)))
        total, n = total + float(reward), n + 1
        hour, day = pol._clock(np.asarray(obs, dtype=float))
        trace.append((float(reward), hour, day, pol.outside_ema - 273.15, float(obs[pol.count_col])))
        if term or trunc:
            break
    np.save(f"{trace_dir}/{name}__{key.replace('/', '__')}.npy", np.array(trace, np.float64))
    return {"scenario": key, "config": name, "score": abs(total / n), "steps": n,
            "guarded": pol.stats.get("guarded_steps", 0)}


def main() -> None:
    from sbx.scenarios import scenario_info, split_dirs

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--scenarios", type=int, default=6, help="tune scenarios, evenly spread by mean temperature")
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--offset", type=float, default=0.4)
    ap.add_argument("--configs", nargs="*", default=None, help="'output=value[,output=value]' instead of the default set")
    a = ap.parse_args()

    info = scenario_info()
    keys = sorted((paths.scenario_key(d) for d in split_dirs("tune")), key=lambda k: (info[k]["mean_temp_c"], k))
    keys = [keys[int((i + 0.5) * len(keys) / a.scenarios)] for i in range(a.scenarios)]
    configs = {"p12": {}}
    configs |= {f"noise_{s}_hold{h}": {"std": s, "hold": h} for s, h in ((0.3, 1), (0.3, 12), (0.1, 1), (0.1, 12))}
    configs |= {f"{o}{sign * a.offset:+.1f}": {o: sign * a.offset} for o in OUTPUTS for sign in (1, -1)}

    if a.configs:
        configs = {"p12": {}} | {c: {k: float(v) for k, v in (p.split("=") for p in c.split(","))} for c in a.configs}
        unknown = {k for c in configs.values() for k in c} - set(OUTPUTS)
        if unknown:
            ap.error(f"unknown outputs {sorted(unknown)}")

    out = paths.RESULTS / "rl" / f"{a.run}.jsonl"
    traces = out.parent / f"{a.run}_traces"  # per step: reward, then hour, weekday, 24 h mean outdoor C, people after it
    traces.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("w") as f, ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(run, k, n, c, a.steps, str(traces)) for n, c in configs.items() for k in keys]
        for j in as_completed(jobs):
            rows.append(j.result())
            f.write(json.dumps(rows[-1]) + "\n")
            f.flush()
    s = {(r["config"], r["scenario"]): r["score"] for r in rows}
    print("gain vs p12 (%), + is better; mean outdoor C:", [info[k]["mean_temp_c"] for k in keys])
    base = np.array([s["p12", k] for k in keys])
    print(f"{'p12 score':18s}", np.round(base, 5))
    for n in list(configs)[1:]:
        x = np.array([s[n, k] for k in keys])
        print(f"{n:18s} plain {100 * (1 - x.mean() / base.mean()):+7.2f}", np.round(100 * (1 - x / base), 2))
    print("guarded steps:", sum(r["guarded"] for r in rows))


if __name__ == "__main__":
    main()
