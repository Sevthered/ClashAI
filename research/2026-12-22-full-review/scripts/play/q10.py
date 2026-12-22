from lib import *
z=np.load("/Users/sebastian/ClashAI/data/gen/xbow30_ft_ws80.npz",allow_pickle=True)
tok=z["tok"];off=z["off"];sc=z["sc"];g=z["y_gate"];rep=z["rep"];n=np.diff(off);off=off[:-1]
row=np.repeat(np.arange(len(off)),n);en=tok[:,2]==1
dy=np.full(len(off),0.);np.maximum.at(dy,row[en],tok[en,5])
t=sc[:,0]*300;el=sc[:,3]*10;y=dy*32
ctx=lambda y:np.where(y<17,0,np.where(y<21,1,2));names=["no enemy in my half","deepest 17-21","deepest >21"]
eb=lambda e:np.digitize(e,[1,3,5,7,9]);en_=["<1","1-3","3-5","5-7","7-9","9+"]
# agent, only decisions; time per decision = gap to the next read (cap 1.5 s)
A=pickle.load(open(P+"ag.pkl","rb"))
def agent_tab(runs,T0,T1):
    out=[]
    for m in A:
        if m["run"] not in runs or (m["run"],m["n"])==("auto23",10): continue
        time=np.zeros((3,6));pl=np.zeros((3,6));R=m["rows"]
        for a,b in zip(R,R[1:]):
            tt=a["reads"]["t_sec"]
            if not T0<=tt<T1 or a["reads"]["elixir"] is None: continue
            ys=[u[3] for u in a["reads"]["units"]+a["reads"].get("held_units",[]) if u[1]==1];d=max(ys or [0])
            i,j=int(ctx(np.array(d))),int(eb(a["reads"]["elixir"]+.5))
            time[i,j]+=min(1.5,b["t_host"]-a["t_host"]);pl[i,j]+=bool(a["decision"]["play"] and a.get("accepted"))
        out.append((time,pl))
    return out
def hz(L):
    T=sum(a for a,_ in L);N=sum(b for _,b in L);return N/np.maximum(T,1e-9),T,N
for T0,T1 in((10,120),(120,180)):
    q=(t>=T0)&(t<T1);c=ctx(y);e=eb(el)
    Hr=np.zeros((3,6));Hn=np.zeros((3,6))
    for i in range(3):
        for j in range(6):
            k=q&(c==i)&(e==j);p=(g[k]==1).sum();w=(g[k]==0).sum();Hr[i,j]=p/(4*w+p) if p+w else np.nan;Hn[i,j]=p+w
    L=agent_tab(["auto23","auto24","auto26","auto27"],T0,T1);r,TT,N=hz(L);rng=np.random.default_rng(0)
    B=np.array([hz([L[k] for k in rng.integers(0,len(L),len(L))])[0] for _ in range(300)]);lo,hi=np.percentile(B,[2.5,97.5],axis=0)
    print(f"--- plays per second, t {T0}-{T1}")
    for i in range(3):
        print("%-22s"%names[i]," ".join("%s: h%.2f a%.2f[%.2f,%.2f]"%(en_[j],Hr[i,j],r[i,j],lo[i,j],hi[i,j]) for j in range(6)))
    print("  agent seconds/match",(TT/len(L)).round(1).tolist())
