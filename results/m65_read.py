"""Reads results/m65_day: gain of each arm held every day, of the best pick per day, and by weekday (PLAN.md, Dec 17)."""
import glob
import json
import sys

import numpy as np

T = {}
for f in sorted(glob.glob((sys.argv[1] if len(sys.argv) > 1 else "results/m65_day") + "/*.json")):
    d = json.load(open(f))
    X = d["decisions"]
    base = sum(-x["base"] for x in X) / 2            # 46 h windows overlap: about two working days each
    arms = [a for a in X[0]["values"] if a != "base"]
    always = {a: 100 * sum(x["values"][a] for x in X) / base for a in arms}
    best = 100 * sum(max(x["values"].values()) for x in X) / base
    name = f.split("/")[-1][9:-5]
    print(f"\n{name}  realized {d['gain_pct']:+.2f}%  predicted {best:+.2f}%  {d['seconds']} s")
    print("  always:", "  ".join(f"{a} {v:+.2f}" for a, v in sorted(always.items(), key=lambda t: -t[1])))
    for x in X:
        v = sorted(x["values"].items(), key=lambda t: -t[1])[:3]
        print(f"   day {x['day']} {x['ema']:+.0f}C", "  ".join(f"{a} {-200 * g / x['base']:+.1f}" for a, g in v))
