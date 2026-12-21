"""Dec 18: read m78 (other teams' ideas over p19 on validation; occupancy seed 101 check)."""
import glob, os, numpy as np

def load(d):
    return {os.path.basename(f)[:-4]: -np.load(f)['reward'].sum() for f in glob.glob(d + '/*.npz')}

def cold(k):
    return any(w in k for w in ('fairbanks', 'minneapolis', 'denver'))

BASE = __import__('sys').argv[1] if len(__import__('sys').argv) > 1 else 'results/m78_nb/WarmupHBD@h1000'
base = load(''+BASE)
for arm in ('n_ahu10', 'n_ahu', 'n_s92', 'n_eos', 'n_both'):
    b = load(BASE.rsplit('@', 1)[0] + '@' + arm)
    ks = sorted(set(b) & set(base))
    if not ks: continue
    g = np.array([100 * (base[k] - b[k]) / base[k] for k in ks])
    x, y = sum(base[k] for k in ks), sum(b[k] for k in ks)
    c = np.array([cold(k) for k in ks])
    worst = ks[int(np.argmin(g))]
    print(f"{arm:8s} n={len(ks):2d} plain {100 * (x - y) / x:+.3f}%  mean {g.mean():+.3f}%  better/worse {(g > 0.01).sum()}/{(g < -0.01).sum()}"
          f"  cold-ish mean {g[c].mean() if c.any() else 0:+.3f}% (n={c.sum()})  worst {worst} {g.min():+.2f}%")
for seed in ('17321', '101'):
    p = load(f'results/m78_seed{seed}/WarmupHBD@h1000'); h = load(f'results/m78_seed{seed}/HeatBalanceDispatchPolicy')
    ks = sorted(set(p) & set(h))
    if not ks: continue
    g = [100 * (h[k] - p[k]) / h[k] for k in ks]
    print(f"seed {seed:5s}: p19 over HBD plain {100 * (1 - sum(p[k] for k in ks) / sum(h[k] for k in ks)):+.2f}%  mean {np.mean(g):+.2f}%  "
          + ' '.join(f"{k.split('__')[1]} {v:+.1f}" for k, v in zip(ks, g)))
