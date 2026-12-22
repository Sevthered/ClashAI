from lib import *
H=[m for m in human()]; A=agent(["auto23","auto24","auto26","auto27"])
def pts(ms,c,T0=0,T1=180): return [[(min(p[2],18-p[2]),p[3]) for p in m["me"] if p[1]==c and p[2] is not None and T0<=p[0]<T1] for m in ms]
xe=[0,3,6,9.01]; ye=[0,14.5,17,19,21,24,27,33]
xl=["edge","mid","ctr"]; yl=["enemy<14.5","river","bridge17-19","19-21","21-24","24-27","back27+"]
for c in C:
    h=pts(H,c);a=pts(A,c)
    fh=np.concatenate([np.array(q).reshape(-1,2) for q in h]);fa=np.concatenate([np.array(q).reshape(-1,2) for q in a])
    hh=np.histogram2d(fh[:,1],fh[:,0],[ye,xe])[0]/len(fh);ha=np.histogram2d(fa[:,1],fa[:,0],[ye,xe])[0]/len(fa)
    print(f"== {c} n hum {len(fh)} agent {len(fa)}   TV {abs(hh-ha).sum()/2:.2f}   mean y hum {fh[:,1].mean():.1f} ag {fa[:,1].mean():.1f}")
    print("%12s"%""," ".join("%13s"%s for s in xl))
    for i in range(len(yl)): print("%12s"%yl[i]," ".join("%5.1f / %5.1f"%(100*hh[i,j],100*ha[i,j]) for j in range(3)))
    # top tiles
    f=lambda P:collections.Counter((round(float(x)*2)/2,round(float(y)*2)/2) for x,y in P)
    th,ta=f(fh),f(fa); print("  hum top",[(k,round(100*v/len(fh),1)) for k,v in th.most_common(6)]); print("  ag  top",[(k,round(100*v/len(fa),1),"hum %.1f"%(100*th[k]/len(fh))) for k,v in ta.most_common(8)])
