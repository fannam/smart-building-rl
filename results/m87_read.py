import numpy as np
a,b=np.load('results/m87_base.npy'),np.load('results/m87_duty.npy'); np.set_printoptions(suppress=True,linewidth=200)
print('rows',len(a),len(b),'steps on/off active',int(((b[:,3]>=.85)&(b[:,3]<1)).sum()))
for d in range(3):
  for g in np.unique(a[:,1]):
    x,y=[Z[(Z[:,1]==g)&(Z[:,0]//288==d)] for Z in(a,b)]; m=(y[:,3]>=.85)&(y[:,3]<1); ks=set(y[m,0]); X=x[np.isin(x[:,0],list(ks))]; Y=y[m]
    if len(Y)<4: continue
    f=lambda Z:f"elec {Z[:,6].mean()/1e3:5.2f} kW, into used {Z[:,7].mean()/1e3:5.2f}, into empty {Z[:,8].mean()/1e3:5.2f}, on {Z[:,2].mean():.2f}, pressure {Z[Z[:,2]>0,4].mean() if Z[:,2].any() else 0:.0f}, supply {Z[Z[:,2]>0,5].mean() if Z[:,2].any() else 0:.1f} C, used zones {np.nanmean(Z[:,11]):.1f}"
    print(f"day {d} handler {int(g)} ({len(Y)} steps)\n   always on: {f(X)}\n   on/off:    {f(Y)}")
    o=Y[Y[:,2]>0]; print('     room to limit before on-steps',o[:9,9].round(2),'overshoot',o[:9,10].round(2))
