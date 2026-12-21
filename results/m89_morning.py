"""Where the optimum differs from p20 on one morning, and whether the linear copy reproduces p20's own temperatures (m84 caches)."""
import sys; src = open('results/m84_lp.py').read().split("act = {}; tot_")[0]; exec(src)
np.set_printoptions(suppress=True, linewidth=220, precision=2)
sl = slice(s0, s0 + n); g5, c5, sp5, T5 = (d[k][sl].astype(float) for k in ('g', 'coil', 'supply', 'est')); Q = g5 * (sp5 - T5) + c5
import re
names = [f'VAV_{i + 1}' for i in range(nz)]; order = sorted(range(nz), key=lambda i: names[i]); Q, g5, c5, T5 = Q[:, order], g5[:, order], c5[:, order], T5[:, order]
chk = np.corrcoef(d['area'].astype(float)[order], z['cells'])[0, 1]; print('zone areas, controller vs simulator after reordering: correlation', round(chk, 4), '| before', round(np.corrcoef(d['area'].astype(float), z['cells'])[0, 1], 3))
blk = lambda X: X.reshape(nb, BL, nz).mean(1); run = np.zeros((n, nz))
Tm = (y + A @ blk(Q).ravel()).reshape(nb, nz); Te = d['est'][s0 + BL:s0 + n + 1:BL].astype(float); Te = Te[:nb][:, order]
i0 = np.argmin(abs(hb - 4)); err = (Tm[:len(Te)] - Te)
print('model minus p20 actual temperature, mean (spread) at', [(round(float(hb[i]), 1), err[i].mean().round(2), err[i].std().round(2)) for i in range(i0, min(len(err), i0 + 60), 4)])
s, B = solve(M['gone']); x = s.x.reshape(2, nb, nz); To = (y + B @ s.x).reshape(nb, nz); Qo = x[1] - x[0] * (ref - sup.reshape(nb, nz))
print(' hour | heat delivered kW p20, best | coil kW p20, best | air W/K p20, best | zone temp p20, best | zones below 21 C p20, best | supply+vent cost share')
for i in range(i0 - 8, i0 + 24):
    j = slice(i * BL, i * BL + BL); print(f"{hb[i]:6.2f} | {Q[j].mean(0).sum()/1e3:6.1f} {Qo[i].sum()/1e3:6.1f} | {c5[j].mean(0).sum()/1e3:6.1f} {x[1][i].sum()/1e3:6.1f} | {g5[j].mean(0).sum():6.0f} {x[0][i].sum():6.0f} | {Te[i].mean()-273.15:5.2f} {To[i].mean()-273.15:5.2f} | {(Te[i]<294-.05).sum():3d} {(To[i]<294-.05).sum():3d}")
W = slice(i0 - 8, i0 + 20); print('04-09 h totals (kWh): heat delivered p20', round(Q.reshape(nb, BL, nz).mean(1)[W].sum() / 4e3, 1), 'best', round(Qo[W].sum() / 4e3, 1), '| coil p20', round(blk(c5)[W].sum() / 4e3, 1), 'best', round(x[1][W].sum() / 4e3, 1))
print('real air term: coil per heat delivered, p20', round(c5[(hour > 4) & (hour < 9)].sum() / Q[(hour > 4) & (hour < 9)].sum(), 3), 'best', round(x[1][W].sum() / Qo[W].sum(), 3))
