import glob, os, numpy as np
for a in ('d10', 'd20'):
    X = Y = 0; g = []; o = []
    for s in (202, 303):
        x = y = 0
        for f in sorted(glob.glob(f'results/m102_seed{s}/WarmupHBD@p21/*.npz')):
            h = f.replace('@p21', '@' + a)
            if not os.path.exists(h): continue
            A, B = np.load(f), np.load(h); u, v = -A['reward'].sum(), -B['reward'].sum(); x += u; y += v
            g.append((100 * (1 - v / u), 100 * (np.abs(A['comfort']).sum() - np.abs(B['comfort']).sum()) / u, f"{os.path.basename(f).split('__')[1][:-4]}/{s}"))
        o.append(f'seed {s} {100 * (1 - y / x):+.2f}%'); X += x; Y += y
    print(a, 'vs p21', *o, f"| pooled {100 * (1 - Y / X):+.2f}% better/worse {sum(q[0] > .02 for q in g)}/{sum(q[0] < -.02 for q in g)} |", ', '.join(f'{n} {q:+.2f} (comfort {c:+.2f})' for q, c, n in sorted(g) if abs(q) > .02))
