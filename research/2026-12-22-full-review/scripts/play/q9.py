from lib import *
import json
z=np.load("/Users/sebastian/ClashAI/data/gen/xbow30_ft_ws80.npz",allow_pickle=True)
tok=z["tok"];off=z["off"];sc=z["sc"];g=z["y_gate"];rep=z["rep"];n=np.diff(np.append(off,len(tok)))
print("token sample",tok[off[2000]:off[2000]+3]); print("sc",sc[2000][:7],sc[2000][-18:])
t=sc[:,0]*300;el=sc[:,3]*10
np.savez(P+"npz_lite.npz",t=t,el=el,g=g,rep=rep,off=off,n=n,side=tok[:,1],x=tok[:,2],y=tok[:,3])
