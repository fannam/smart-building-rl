"""p20 against the optimum (m90), morning only: energy, heat delivered, airflow, temperatures."""
import sys, glob, numpy as np
for f in sorted(glob.glob('results/m90/best_*_gone.npz')) if len(sys.argv) < 2 else sys.argv[1:]:
    b = np.load(f); hb = b['hb']; p = float(b['p20']); Q0, Q1 = b['Qp'].sum(1) / 1e3, b['q'].sum(1) / 1e3; T0, T1 = b['Tp'] - 273.15, b['T'] - 273.15
    ok = (hb < 19) | True; nz = T0.shape[1]
    print(f"{f[13:-9]}: energy only, p20 -> optimum {100*b['en'].sum()/p:.1f} -> {100*b['e'].sum()/p:.1f}; heat delivered {Q0.sum()/4:.0f} -> {Q1.sum()/4:.0f} kWh")
    s = (hb >= 3.75) & (hb < 8); m = np.abs(b['en'] - b['e']) / p > 0
    for i in np.flatnonzero(s): print(f"   {hb[i]:5.2f} energy {100*b['en'][i]/p:5.2f} {100*b['e'][i]/p:5.2f} | heat kW {Q0[i]:6.1f} {Q1[i]:6.1f} | end temp mean {T0[i].mean():5.2f} {T1[i].mean():5.2f}, coldest {T0[i].min():5.2f} {T1[i].min():5.2f} | zones heating {(b['Qp'][i]>200).sum():2d} {(b['q'][i]>200).sum():2d} of {nz}")
