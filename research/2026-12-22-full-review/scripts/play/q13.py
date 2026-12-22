from lib import *
z=np.load("/Users/sebastian/ClashAI/data/gen/xbow30_ft_ws80.npz",allow_pickle=True)
tok=z["tok"];off=z["off"];sc=z["sc"];g=z["y_gate"];yc=z["y_card"];hc=z["hand_card"];n=np.diff(off);off=off[:-1]
row=np.repeat(np.arange(len(off)),n);en=tok[:,2]==1
dy=np.zeros(len(off));np.maximum.at(dy,row[en],tok[en,5]);y=dy*32
t=sc[:,0]*300;el=sc[:,3]*10
V={2:"archers",26:"electro-spirit",33:"fireball",65:"knight",103:"skeletons",107:"tesla",108:"the-log",117:"x-bow"}
xin=(hc==117).any(1)
A=[m for m in pickle.load(open(P+"ag.pkl","rb")) if m["run"]!="auto25"]
for T0,T1 in((20,120),(120,180)):
  for nm,lo,hi in(("no enemy y>13",-1,13),("deepest 13-17",13,17),("deepest >17",17,40)):
    for e0,e1 in((6,8),(8,10.1)):
        q=(t>=T0)&(t<T1)&xin&(y>lo)&(y<=hi)&(el>=e0)&(el<e1);p=(q&(g==1)).sum();w=(q&(g==0)).sum();xp=(q&(g==1)&(yc==117)).sum()
        c=collections.Counter(V.get(int(k)) for k in yc[q&(g==1)])
        per=[]
        for m in A:
            T=X=Pn=0;cc=collections.Counter()
            R=m["rows"]
            for a,b in zip(R,R[1:]):
                rd=a["reads"]
                if not T0<=rd["t_sec"]<T1 or "x_bow" not in rd["hand"] or rd["elixir"] is None or not e0<=rd["elixir"]+.5<e1+.4: continue
                d=max([u[3] for u in rd["units"]+rd.get("held_units",[]) if u[1]==1] or [0])
                if not lo<d<=hi: continue
                T+=min(1.5,b["t_host"]-a["t_host"])
                if a["decision"]["play"] and a.get("accepted"): Pn+=1;cc[K(a["decision"]["card"])]+=1
            per.append((T,Pn,cc["x-bow"],cc))
        T=sum(x[0] for x in per);Pn=sum(x[1] for x in per);X=sum(x[2] for x in per);rng=np.random.default_rng(0);b=[]
        for _ in range(500):
            s=[per[i] for i in rng.integers(0,len(per),len(per))];b.append(sum(x[2] for x in s)/max(1e-9,sum(x[0] for x in s)))
        cc=sum((x[3] for x in per),collections.Counter())
        print("t%d-%d %-14s el%g-%g | HUM play/s %.2f XB/s %.3f XBshare %.0f%% (n%d) | AG play/s %.2f XB/s %.3f [%.3f,%.3f] XBshare %.0f%% (n%d, %.0fs) %s"%(T0,T1,nm,e0,e1,p/(4*w+p),xp/(4*w+p),100*xp/p,p,Pn/T,X/T,*np.percentile(b,[2.5,97.5]),100*X/max(1,Pn),Pn,T,dict(cc.most_common(4))), {k:round(100*v/p) for k,v in c.most_common(4)})
