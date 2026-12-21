"""Duty arms against p20 (same first steps of the 30-day kit runs): gain, comfort part, gain by hour."""
import glob, os, sys, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else 'results/m86_duty'; B = sys.argv[2] if len(sys.argv) > 2 else 'results/m76_kit/WarmupHBD@n_eos'
for d in sorted(glob.glob(R + '/*@*')):
    g, X, Y = [], 0, 0
    for f in sorted(glob.glob(d + '/*.npz')):
        b = np.load(f); a = np.load(B + '/' + os.path.basename(f)); n = min(len(a['reward']), len(b['reward'])); S = -a['reward'][:n].sum(); e = b['reward'][:n] - a['reward'][:n]; h = a['local_hour'][:n]
        g.append(100 * e.sum() / S); X += S; Y -= b['reward'][:n].sum(); c = 100 * (np.abs(a['comfort'][:n]).sum() - np.abs(b['comfort'][:n]).sum()) / S
        print(f"{d.split('@')[-1]:6s} {os.path.basename(f)[9:-4]:24s} {g[-1]:+6.2f}%  comfort {c:+5.2f}  " + ' '.join(f"{p}-{q}h {100*e[(h>=p)&(h<q)].sum()/S:+.2f}" for p, q in ((0, 6), (6, 13), (13, 15), (15, 17), (17, 19.1))))
    if g: print(f"{d.split('@')[-1]:6s} n={len(g)} plain {100*(1-Y/X):+.2f}% mean {np.mean(g):+.2f}% better/worse {sum(x>.02 for x in g)}/{sum(x<-.02 for x in g)}")
