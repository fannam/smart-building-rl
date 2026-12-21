import glob, numpy as np, os
for f in sorted(glob.glob('results/m81_ledger/*.npz')):
    d = np.load(f); T = d['est'] - 273.15; run = np.zeros_like(T, bool)
    for i, m in enumerate(d['members']): run[:, m[m >= 0]] = d['ahu'][:, i:i+1, 0] > 0
    now = d['now'].astype(bool); rel = d['released'].astype(bool); lo, hi = d['comfort'] - 273.15
    m = now[:, None] & ~rel & run; heat = d['coil'] > 0; least = None
    Q = d['g'] * (d['supply'] - d['est']) + d['coil']
    cool = m & (Q < 0); hot = m & heat
    print(f"{os.path.basename(f)[:-4]:32s} area {np.percentile(d['area'],[5,50,95]).round(0)} m2 | handlers on {100*d['ahu'][now][:,:,0].mean():.0f}% of day")
    for name, s, gap in (('cooled zones, K below the upper limit', cool, hi - T), ('heated zones, K above the lower limit', hot, T - lo)):
        if s.sum() > 50:
            w = np.abs(Q) if name[0]=='c' else d['coil']
            print(f"     {name}: share {100*s.sum()/max(m.sum(),1):.0f}%  mean {gap[s].mean():.2f}  heat-weighted {np.average(gap[s],weights=w[s]):.2f}  p10/50/90 {np.percentile(gap[s],[10,50,90]).round(2)}")
    r = now[:, None] & rel & run
    print(f"     released zones get {100*np.abs(Q[r]).sum()/np.abs(Q[now]).sum():.0f}% of the daytime heat moved; zone-steps released {100*rel[now].mean():.0f}%")
