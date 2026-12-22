"""Dec 21: p20's most expensive discomfort: per scenario-day and part of the day, % of the scenario's loss over the run."""
import glob, os, numpy as np
for d in ('results/m78_nb', 'results/m76_test', 'results/m76_kit'):
    fs = sorted(glob.glob(d + '/WarmupHBD@n_eos/*.npz')); ev = []; tot = 0; cp = np.zeros(3)
    if not fs: print(d, 'no p20 runs'); continue
    for f in fs:
        k = np.load(f); r = -k['reward']; c = np.abs(k['comfort']); h = k['local_hour']; tot += r.sum(); day = ((np.arange(len(r)) + 72) // 288)
        for i, (a, b) in enumerate(((5.9, 9), (9, 13), (13, 19.1))):
            m = (h >= a) & (h < b); cp[i] += c[m].sum()
            for x in np.unique(day[m]):
                q = c[m & (day == x)].sum(); ev.append((100 * q / r.sum(), q, os.path.basename(f)[9:-4], int(x), ('06-09', '09-13', '13-19')[i]))
    print(f"\n{d} n={len(fs)}: discomfort % of plain loss, 06-09 / 09-13 / 13-19 h: {np.round(100 * cp / tot, 2)}")
    for name in ('06-09', '09-13', '13-19'):
        e = sorted([x for x in ev if x[4] == name], reverse=True); s = np.array([x[1] for x in e])
        print(f"  {name}: top 10 events hold {100 * np.sort(s)[::-1][:10].sum() / s.sum():.0f}% |", '; '.join(f'{x[2]} d{x[3]} {x[0]:.1f}%' for x in e[:7]))
