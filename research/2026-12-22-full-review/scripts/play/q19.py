from lib import *
z=np.load("/Users/sebastian/ClashAI/data/gen/xbow30_ft_ws80.npz",allow_pickle=True)
sc=z["sc"];g=z["y_gate"]==1;t=sc[:,0]*300;el=sc[:,3]*10;yc=z["y_card"]
V={2:"archers",26:"electro-spirit",33:"fireball",65:"knight",103:"skeletons",107:"tesla",108:"the-log",117:"x-bow"}
k=g&(t<180);print("human npz elixir at play t<180 %.2f"%el[k].mean(),{V[c]:round(float(el[k&(yc==c)].mean()),2) for c in V})
A=agent(["auto23","auto24","auto26","auto27"]);print("agent read+0.5",{c:round(float(np.nanmean([min(10,p[4]+.5) for m in A for p in m["me"] if p[0]<180 and p[1]==c])),2) for c in C},"all %.2f"%np.nanmean([min(10,p[4]+.5) for m in A for p in m["me"] if p[0]<180]))
# in low: share plays at el<4 before
print("plays made at elixir<4: hum %.3f"%(el[k]<4).mean(),"ag %.3f"%np.mean([p[4]+.5<4 for m in A for p in m["me"] if p[0]<180 and p[4]==p[4]]))
# time share of elixir <=2 (cannot answer): human from wait+play reweight: use wait rows only (uniform 4 s samples)
w=(z["y_gate"]==0)
for T0,T1 in((20,120),(120,180)):
    q=w&(t>=T0)&(t<T1);p=g&(t>=T0)&(t<T1)
    f=lambda th:((el[q]<th).sum()*4+(el[p]<th).sum())/(q.sum()*4+p.sum())
    v=[]
    for m in A:
        r=[x["reads"]["elixir"] for x in m["m"]["rows"] if T0<=x["reads"]["t_sec"]<T1 and x["reads"]["elixir"] is not None]
        if r: v.append([np.mean(np.array(r)<th) for th in(3,)])
    v=np.array(v);print("time share with <3 elixir t%d-%d hum %.3f ag %.3f"%(T0,T1,f(3),v.mean()),boot(v[:,0]).round(3))
# elixir at the moment an opponent's threat (win-con/big) first appears
CU=cards_units();norm=lambda c:c.replace("p.e.k.k.a","pekka").replace(".","")
B=("hog-rider","royal-hogs","ram-rider","battle-ram","giant","royal-giant","balloon","mini-pekka","prince","dark-prince","mega-knight","pekka","golem","goblin-giant","electro-giant","elite-barbarians","skeleton-barrel")
SUP=("witch","wizard","musketeer","electro-wizard","magic-archer","dart-goblin","princess","ice-wizard","firecracker")
H=human(999)
def el_at(me,tt,off):
    e=5.;l=0.
    for p in me:
        if p[0]>tt: break
        e=min(10,e+gen(l,p[0]))-COST[p[1]];l=p[0]
    return min(10,e+gen(l,tt)+off)
hv=[[el_at(m["me"],t,1.0) for t,c,x,y in m["op"] if norm(c) in B and 20<t<180] for m in H];hv=[(np.mean(v),np.mean(np.array(v)<3)) for v in hv if v]
av=[]
for m in A:
    if "odeck" not in m["m"]: continue
    m["m"]["odeck"]=[(norm(c),l) for c,l in m["m"]["odeck"]]
    R=m["m"]["rows"];T=np.array([r["reads"]["t_sec"] for r in R]);v=[]
    for e in oppevents(m["m"],CU):
        if e[1] in B and 20<e[0]<180:
            q=R[int(np.argmin(abs(T-e[0])))]["reads"]["elixir"]
            if q is not None: v.append(q+.5)
    if v: av.append((np.mean(v),np.mean(np.array(v)<3)))
hv,av=np.array(hv),np.array(av)
print("elixir in bank when a big threat appears: hum %.2f %s ag %.2f %s"%(hv[:,0].mean(),boot(hv[:,0],500).round(2),av[:,0].mean(),boot(av[:,0]).round(2)),"| share <3: hum %.2f ag %.2f"%(hv[:,1].mean(),av[:,1].mean()),boot(av[:,1]).round(2),len(hv),len(av))
def inh(me,c,t):
    b=[p[1] for p in me if p[0]<t]
    return (len(b)-1-max(i for i,x in enumerate(b) if x==c)>=4) if c in b else len(set(b))>=7
for lo in(4,6):
    o=[]
    for ms,ag in((H,0),(A,1)):
        per=[]
        for m in ms:
            if ag and "odeck" not in m["m"]: continue
            ev=[(e[0],e[1]) for e in(oppevents(m["m"],CU) if ag else m["op"])];k=n=0
            for tt,c in ev:
                if norm(c) not in SUP or not inh(m["me"],"fireball",tt): continue
                E=el_at(m["me"],tt,1.0) if not ag else (min((abs(r["reads"]["t_sec"]-tt),(r["reads"]["elixir"] or 0)+.5) for r in m["m"]["rows"])[1])
                if E<lo: continue
                n+=1;k+=any(p[1]=="fireball" and tt<=p[0]<=tt+8 for p in m["me"])
            if n: per.append((k,n))
        per=np.array(per,float);r=np.random.default_rng(0);b=[(lambda s:s[:,0].sum()/s[:,1].sum())(per[r.integers(0,len(per),len(per))]) for _ in range(500)]
        o.append("%.2f %s n%d m%d"%(per[:,0].sum()/per[:,1].sum(),np.percentile(b,[2.5,97.5]).round(2),per[:,1].sum(),len(per)))
    print("fireball <=8s after support troop, in hand, elixir>=%d: hum %s | ag %s"%(lo,*o))
