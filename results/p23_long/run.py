"""Dec 23: the submitted p23 file, full 30-day episodes on every unseen building (val, test, test_large: 24 buildings, 168 scenarios).

So far p23 was only run for 4 days there. The built files are run, not the repo classes, and what their wrapper hides is recorded:
caught controller errors, repaired actions, guarded steps. References: p12 (public 0.00919) on val + test, p22 on the cold and deep-cold ones
(p23 differs from p22 only there).

    python results/p23_long/run.py --workers 30 --hours 11      # again to resume; most important runs first
    python results/p23_long/run.py --cold --workers 2 --hours 3      # the local part (Dec 23)
    python results/p23_long/run.py --report

Pass marks, set before any result:
  1. no caught errors, repaired actions, guarded steps, or non-finite rewards, and every episode reaches 8,640 steps;
  2. val + test: p23 at least 1% better than p12 (plain), and no scenario more than 3% worse;
  3. cold and deep cold, val + test: p23 better than p22 (plain) over the 30 days, and no scenario more than 3% worse;
  4. no drift: p23's gain over p12 in days 16-30 is positive too.
"""
import argparse, hashlib, importlib, json, multiprocessing as mp, os, sys, time, traceback
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

BUILDS = {"p23": ("p23_coldobs", "5dbfb463"), "p12": ("p12_mht_cold", "b3407f89"), "p22": ("p22_sure90", "e03e586d")}
FULL = 8640


def job(a):
    arm, scenario, out, steps = a
    try:
        from sbx import paths
        from sbx.env import rollout

        cls = importlib.import_module(f"results.probes.{BUILDS[arm][0]}.inference").SafePolicy
        made = []

        def make(meta, spec):
            made.append(cls(meta, spec))
            return made[0]
        s, arr = rollout(Path(scenario), make, paths.KIT, steps)
        p = made[0]
        r = {"steps": s["steps"], "score": s["score"], "errors": p.controller_errors, "guarded": p.stats.get("guarded_steps", 0),
             "fixes": sum(p._sanitize.fixes.values()) + sum(s["sanitizer_fixes"].values()), "finite": bool(np.isfinite(arr).all()),
             "policy_ms": 1000 * s["seconds"]["policy"] / s["steps"], "wall": s["seconds"]["wall"], "lead_scale": float(p.lead_scale),
             "water_scale": float(getattr(p, "water_scale", 1.0))}
        with open(out + ".tmp", "wb") as f:
            np.savez_compressed(f, loss=-arr[0], info=json.dumps(r))
        os.replace(out + ".tmp", out)
        return arm, scenario, r
    except Exception:
        return arm, scenario, {"failed": traceback.format_exc()}


def plan(out):
    from sbx.scenarios import load_manifest, scenario_dir

    S = [s for s in load_manifest()["scenarios"] if s["split"] in ("val", "test", "test_large")]
    cold = lambda s: s["climate"] in ("deep_cold", "cold")
    main = sorted((s for s in S if s["split"] != "test_large"), key=lambda s: not cold(s))
    large = sorted((s for s in S if s["split"] == "test_large"), key=lambda s: not cold(s))
    J = [("p23", s) for s in main] + [("p22", s) for s in main if cold(s)] + [("p12", s) for s in main] + [("p23", s) for s in large]
    return [(a, s, str(scenario_dir(s)), str(out / a / f"{s['building']}__{s['weather']}.npz")) for a, s in J]


def report(J):
    R = {}
    for a, s, _, f in J:
        if Path(f).exists():
            z = np.load(f)
            R[a, s["building"] + "/" + s["weather"]] = (z["loss"].astype(float), json.loads(str(z["info"])), s)
    print(f"{len(R)} of {len(J)} runs done")
    P = [(k[1], v) for k, v in R.items() if k[0] == "p23"]
    if not P:
        return
    bad = [(k, v[1]) for k, v in P if v[1]["errors"] or v[1]["fixes"] or v[1]["guarded"] or not v[1]["finite"] or v[1]["steps"] != FULL]
    print(f"\n1. p23 health, {len(P)} runs: {'PASS' if not bad else 'FAIL'} ({len(bad)} with errors, repairs, guarded steps or a wrong length); "
          f"slowest policy {max(v[1]['policy_ms'] for _, v in P):.1f} ms/step")
    for k, i in bad:
        print("   ", k, i)

    def compare(ref, keep, title, part=slice(None)):
        K = [k for k, v in P if (ref, k) in R and keep(v[2]) and len(R[ref, k][0]) == len(v[0])]
        if not K:
            print(f"   {title}: no pairs yet")
            return None, None
        u, v = (np.array([R[a, k][0][part].sum() for k in K]) for a in (ref, "p23"))
        g = 100 * (1 - v / u)
        print(f"   {title}: plain {100 * (1 - v.sum() / u.sum()):+.2f}%, mean {g.mean():+.2f}%, better/worse {(g > .02).sum()}/{(g < -.02).sum()} of {len(K)}, "
              f"worst " + ", ".join(f"{K[i]} {g[i]:+.2f}%" for i in np.argsort(g)[:3]))
        return 100 * (1 - v.sum() / u.sum()), g.min()
    ok = lambda b: "PASS" if b else "FAIL"
    print("\n2. against p12, val + test")
    a, w = compare("p12", lambda s: True, "30 days")
    for c in ("deep_cold", "cold", "mild", "hot"):
        compare("p12", lambda s: s["climate"] == c, f"  {c}")
    if a is not None:
        print("  ", ok(a >= 1 and w >= -3))
    print("\n3. against p22, cold and deep cold, val + test")
    a, w = compare("p22", lambda s: True, "30 days")
    if a is not None:
        print("  ", ok(a > 0 and w >= -3))
    print("\n4. drift: gain over p12 by half")
    compare("p12", lambda s: True, "days 1-15 ", slice(0, FULL // 2))
    a, _ = compare("p12", lambda s: True, "days 16-30", slice(FULL // 2, None))
    if a is not None:
        print("  ", ok(a > 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--steps", type=int, default=FULL)
    ap.add_argument("--only", nargs="*", default=None, help="building/weather, for a smoke test")
    ap.add_argument("--cold", action="store_true", help="only p23 and p22 on the 33 cold and deep-cold val + test scenarios, in pairs")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "p23_long" / "out")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    for d, sha in BUILDS.values():
        assert hashlib.sha256((ROOT / f"results/probes/{d}/inference.py").read_bytes()).hexdigest().startswith(sha), f"{d} is not the submitted file"
    J = [j for j in plan(a.out.resolve()) if a.only is None or f"{j[1]['building']}/{j[1]['weather']}" in a.only]
    if a.cold:
        J = [j for j in J if j[1]["climate"] in ("deep_cold", "cold") and j[1]["split"] != "test_large" and j[0] != "p12"]
        first = {}
        for j in J:
            first.setdefault(j[2], len(first))
        J.sort(key=lambda j: first[j[2]])          # both files of a scenario next to each other: a stopped run still compares
    if not a.report:
        missing = [j[2] for j in J if not (Path(j[2]) / "config.gin").exists()]
        assert not missing, f"{len(missing)} scenario dirs missing: python -m sbx.scenarios generate --splits val test test_large"
        for arm in BUILDS:
            (a.out / arm).mkdir(parents=True, exist_ok=True)
        todo = [(j[0], j[2], j[3], a.steps) for j in J if not Path(j[3]).exists()]
        print(f"{len(todo)} of {len(J)} runs to do, {a.workers} workers, stops after {a.hours} h", flush=True)
        t0, failed, stopped = time.time(), 0, False
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=4) as pool:
            it = pool.imap_unordered(job, todo)
            for i in range(1, len(todo) + 1):
                try:
                    arm, s, r = it.next(timeout=max(1.0, a.hours * 3600 - (time.time() - t0)))
                except mp.TimeoutError:
                    stopped = True
                    print("time limit: stopped; run again to resume", flush=True)
                    break
                failed += "failed" in r
                name = "/".join(Path(s).parts[-2:])
                print(f"[{i}/{len(todo)}] {(time.time() - t0) / 3600:.2f} h {arm} {name} " + (r["failed"] if "failed" in r else
                      f"score={r['score']:.5f} errors={r['errors']} fixes={r['fixes']} guarded={r['guarded']} wall={r['wall']:.0f}s"), flush=True)
        print(f"{failed} failed, {'stopped early' if stopped else 'finished'}", flush=True)
    report(J)
