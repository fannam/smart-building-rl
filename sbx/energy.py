"""Where does the score go, by device? Per-step energy by device from rollouts, mapped onto the reward terms.

The reward's electricity terms (cost + carbon) are split across electrical devices in proportion to each device's
electrical power at that step (price and carbon factors are per step, so they apply to all devices equally); the
gas terms belong to the boilers. Output: share of |score| per device, by climate class and by local hour.

    python -m sbx.energy --policy "sbx.analytical.controller.tunable:TunablePolicy@results/m3_probe/params/default.json" \
        --days 7 --workers 12 --out results/energy/default.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sbx import paths

DEVICES = ("blower", "air_conditioning", "pump", "electric_heating", "gas_boiler")


def run(scenario_dir: str, spec: str, steps: int) -> dict:
    from sbx.env import Sanitizer, load_env, reward_terms, step_context
    from sbx.policies import resolve

    env, meta, aspec = load_env(Path(scenario_dir), paths.KIT)
    obs, _ = env.reset()
    policy, sanitize = resolve(spec)(meta, aspec), Sanitizer(aspec)
    rows = []
    for _ in range(steps):
        obs, reward, term, trunc, _ = env.step(sanitize(policy.get_action(obs)))
        info, resp = env.get_reward_info_and_response()
        comfort, e_cost, g_cost, e_carb, g_carb = reward_terms(env, resp, info)
        hour, weekday, occ = step_context(env, info)
        blower = sum(a.blower_electrical_energy_rate for a in info.air_handler_reward_infos.values())
        ac = sum(abs(a.air_conditioning_electrical_energy_rate) for a in info.air_handler_reward_infos.values())
        pump = sum(b.pump_electrical_energy_rate for b in info.boiler_reward_infos.values())
        gas = sum(b.natural_gas_heating_energy_rate for b in info.boiler_reward_infos.values())
        elec_heat = 0.0
        for b in info.boiler_reward_infos.values():
            elec_heat += getattr(b, "electricity_heating_energy_rate", 0.0)
        rows.append((reward, comfort, e_cost + e_carb, g_cost + g_carb, blower, ac, pump, elec_heat, gas,
                     hour, weekday, occ))
        if term or trunc:
            break
    a = np.asarray(rows, dtype=np.float64)
    elec_w = a[:, 4:8]
    total_e = elec_w.sum(axis=1, keepdims=True)
    share = np.divide(elec_w, total_e, out=np.zeros_like(elec_w), where=total_e > 0)
    loss = np.column_stack([-(a[:, 2:3] * share), -a[:, 3]])  # per-step loss by device (positive = costs score)
    n = len(a)
    hours = a[:, 9].astype(int)
    by_hour = np.array([loss[hours == h].sum(axis=0) / n for h in range(24)])
    return {"scenario": paths.scenario_key(Path(scenario_dir)), "steps": n, "score": float(-a[:, 0].mean()),
            "comfort": float(-a[:, 1].mean()), "device_loss": dict(zip(DEVICES, (loss.sum(axis=0) / n).tolist())),
            "device_kwh_per_day": dict(zip(DEVICES, (np.column_stack([elec_w, a[:, 8]]).mean(axis=0)
                                                     * 24 / 1000).tolist())),
            "by_hour": by_hour.tolist(),
            "occupied_loss": dict(zip(DEVICES, (loss[a[:, 11] > 0].sum(axis=0) / n).tolist()))}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from sbx.policies import resolve
    from sbx.scenarios import scenario_info, weights

    resolve(a.policy)
    dirs = [str(d) for d in paths.discover()]
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(run, dirs, [a.policy] * len(dirs), [a.days * 288] * len(dirs)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))

    info = scenario_info()
    keys = [r["scenario"] for r in res]
    w = weights(keys, info)
    D = np.array([[r["device_loss"][d] for d in DEVICES] for r in res])
    comfort = np.array([r["comfort"] for r in res])
    score = np.array([r["score"] for r in res])
    cold = np.array([info[k]["climate"] == "deep_cold" for k in keys])
    print(f"{len(res)} scenarios, {a.days} d.  cold-weighted score {w @ score:.5f}  (comfort {w @ comfort:.5f})")
    print(f"{'':18s}" + "".join(f"{d:>18s}" for d in DEVICES))
    for name, m, ww in (("cold-weighted", np.ones(len(res), bool), w), ("deep cold", cold, None),
                        ("other", ~cold, None)):
        v = (ww @ D) if ww is not None else D[m].mean(axis=0)
        tot = v.sum() + ((ww @ comfort) if ww is not None else comfort[m].mean())
        print(f"{name:18s}" + "".join(f"{x:11.5f} ({x / tot:4.0%})" for x in v))
    H = np.einsum("s,shd->hd", w, np.array([r["by_hour"] for r in res]))
    print("\ncold-weighted loss by local hour (all devices) and the biggest device:")
    for h in range(24):
        print(f"  {h:02d}h {H[h].sum():.5f}  {DEVICES[int(H[h].argmax())]}")
    O = w @ np.array([[r["occupied_loss"][d] for d in DEVICES] for r in res])
    print("\noccupied-step share of each device's loss:", {d: f"{o / max(x, 1e-12):.0%}" for d, o, x in
                                                        zip(DEVICES, O, w @ D)})


if __name__ == "__main__":
    main()
