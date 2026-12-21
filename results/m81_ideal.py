"""Energy of p20's plan vs delivering the same wanted zone heat ideally (35 C discharge / 12 C supply, no forced flow)."""
import glob, os, numpy as np
for f in sorted(glob.glob('results/m81_ledger/*.npz')):
    d = np.load(f); T = d['est'].astype(float); g = d['g'].astype(float); C = d['coil'].astype(float); S = d['supply'].astype(float); out = d['out'].astype(float) + 273.15
    E = float(d['elec']); act = dict(chill=0., fan=0., coil=0.); idl = dict(chill=0., fan=0., coil=0.); forced = 0.; floor = []; day = [0., 0.]
    now = d['now'].astype(bool)
    for i, m in enumerate(d['members']):
        m = m[m >= 0]; A = d['ahu'][:, i].astype(float); on = A[:, 0] > 0
        G = g[:, m]; tot = np.maximum(G.sum(1), 1e-9); back = (G * T[:, m]).sum(1) / tot; r = A[:, 3]
        mix = r * back + (1 - r) * out; s = A[:, 2]
        chill = np.where(on, tot * np.maximum(mix - s, 0), 0) / 3.5 * E; fan = np.where(on, tot / 1207.2 * np.maximum(A[:, 1], 200) / .9 * (2 - r), 0) * E
        coil = np.where(on, C[:, m].sum(1), 0)
        Q = G * (S[:, m] - T[:, m]) + C[:, m]; wantH = np.where((C[:, m] > 0) & on[:, None], np.maximum(Q, 0), 0)
        hi = d['high'][:, m].astype(float); wantC = np.where(on[:, None] & (T[:, m] > hi - .1), np.maximum(-Q, 0), 0)
        mh = .7 * T[:, m] + .3 * out[:, None]
        ic = (wantH * (308.15 - mh) / np.maximum(308.15 - T[:, m], 1)).sum(1)
        im = np.minimum(.7 * T[:, m] + .3 * out[:, None], T[:, m] * 0 + 1e9); can = np.maximum(im - 285., 0)
        ch = (wantC * can / np.maximum(T[:, m] - 285., 1)).sum(1) / 3.5 * E
        fl = (wantH / np.maximum(308.15 - T[:, m], 1) + wantC / np.maximum(T[:, m] - 285., 1)).sum(1) / 1207.2 * 200 / .9 * 1.3 * E
        for k, v in (('chill', chill), ('fan', fan), ('coil', coil)): act[k] += v.sum()
        for k, v in (('chill', ch), ('fan', fl), ('coil', ic)): idl[k] += v.sum()
        low_fl = np.abs(G / np.maximum(1207.2 * .1 * 2. * np.sqrt(np.maximum(A[:, 1:2], 200) / 2000), 1e-9) - 1) < .02
        floor.append((low_fl & on[:, None]).sum() / max(on.sum() * len(m), 1))
    a, b = sum(act.values()), sum(idl.values())
    print(f"{os.path.basename(f)[:-4]:30s} actual: " + ' '.join(f"{k} {100*v/a:4.1f}" for k, v in act.items()) + ' | ideal delivery: ' + ' '.join(f"{k} {100*v/a:4.1f}" for k, v in idl.items()) + f" | gap {100*(1-b/a):5.1f}% | zone flows at the floor {100*np.mean(floor):.0f}%")
