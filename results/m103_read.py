import glob, os, numpy as np
X = Y = 0; g = []
for f in sorted(glob.glob('results/m103_d10/WarmupHBD@d10/*.npz')):
    k = os.path.basename(f); b = f'results/m100_hot/WarmupHBD@p21/{k}'; b = b if os.path.exists(b) else f'results/m76_kit/WarmupHBD@n_eos/{k}'
    A, B = np.load(b), np.load(f); assert len(A['reward']) == len(B['reward']) == 8640
    u, v = -A['reward'].sum(), -B['reward'].sum(); X += u; Y += v; g.append((100 * (1 - v / u), 100 * (np.abs(A['comfort']).sum() - np.abs(B['comfort']).sum()) / u, k[9:-4]))
print(f"n={len(g)} plain {100 * (1 - Y / X):+.3f}% mean {np.mean([q[0] for q in g]):+.2f}% better/worse {sum(q[0] > .02 for q in g)}/{sum(q[0] < -.02 for q in g)}")
for q, c, n in sorted(g): print(f'{n:24s} {q:+.2f}% comfort {c:+.2f}')
