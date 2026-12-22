"""Dec 21: gains on new occupancy draws. Scored to Tuesday 19:00 (step 732): the last hours only pay for Wednesday's warm-up. Each row: arm against its reference, per seed and pooled."""
import glob, os, numpy as np
D = lambda s, a: f'results/m101_seed{s}/' + (f'{a}/SafePolicy' if a.startswith('p') else f'var/WarmupHBD@{a}')
for a, b in (('p17_neighbors', 'p12_mht_cold'), ('p21_cool', 'p17_neighbors'), ('p21_cool', 'p12_mht_cold'), ('d05', 'p21_cool'), ('d10', 'p21_cool'), ('nosus', 'p21_cool')):
    X = Y = 0; g = []; o = []
    for s in (202, 303):
        x = y = 0
        for f in sorted(glob.glob(D(s, b) + '/*.npz')):
            h = D(s, a) + '/' + os.path.basename(f)
            if not os.path.exists(h): continue
            u, v = -np.load(f)['reward'][:732].sum(), -np.load(h)['reward'][:732].sum(); x += u; y += v; g.append((100 * (1 - v / u), f"{os.path.basename(f).split('__')[1][:-4]}/{s}"))
        o.append(f'seed {s} {100 * (1 - y / x):+.2f}%' if x else 'none'); X += x; Y += y
    if g: print(f"{a:14s} vs {b:14s} {' '.join(o)} | pooled plain {100 * (1 - Y / X):+.2f}% mean {np.mean([q[0] for q in g]):+.2f}% better/worse {sum(q[0] > .02 for q in g)}/{sum(q[0] < -.02 for q in g)} | " + ', '.join(f'{n} {q:+.1f}' for q, n in sorted(g)))
