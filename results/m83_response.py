"""One zone's temperature after a single 5-minute step of 1 kW, from the simulator's own matrices (first 12 steps)."""
import sys
src = open('results/m82_bound.py').read().split('DAYS = 12; n = 288')[0]; sys.argv = [sys.argv[0], sys.argv[1], '2']; exec(src)
T = np.zeros((N, nz)); M = np.zeros((N, nz)); H = []
for k in range(12):
    T, M, y = step(T, M, App if k == 0 else 0 * App[:, :1]); H.append(y.copy())
H = np.array(H); own = np.array([np.diag(h) for h in H]) * 1e3
np.savez('results/m83_' + key.replace('/', '__'), H=H, area=d['area'])
print(key, 'own-zone K per kW-step, median zone, steps 0..11:', np.median(own, 1).round(3)); i = np.argsort(d['area']); print('  small / large zone step 0,1,2:', own[:3, i[2]].round(3), own[:3, i[-3]].round(3))
