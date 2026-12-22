from lib import *
H=human(999);A=agent(["auto23","auto24","auto26","auto27"])
for m in H: m["me"]=[p[:4] for p in m["me"] if p[2] is not None]
for m in A: m["me"]=[p[:4] for p in m["me"]]
def rep(name,f):
    h=[v for v in map(f,H) if v is not None];a=[v for v in map(f,A) if v is not None]
    a3=[v for m in A if m["m"]["run"]!="auto23" for v in [f(m)] if v is not None]
    if not a: print(name,"no agent");return
    print("%-46s hum %.3f [%.3f,%.3f] n%d | ag %.3f [%.3f,%.3f] n%d | new3 %.3f"%(name,np.mean(h),*boot(h,500),len(h),np.mean(a),*boot(a),len(a),np.mean(a3) if a3 else np.nan))
xb=lambda m,T=180:[p for p in m["me"] if p[1]=="x-bow" and p[0]<T]
rep("first xbow time (s, cap180)",lambda m:(xb(m) or [(180,)])[0][0] if m["end"]>170 else None)
rep("no xbow in first 60",lambda m:float(not xb(m,60)) if m["end"]>60 else None)
rep("no xbow in first 120",lambda m:float(not xb(m,120)) if m["end"]>120 else None)
rep("xbow offensive (y<20.5) share",lambda m:np.mean([p[3]<20.5 for p in xb(m)]) if xb(m) else None)
def follow(c,W):
    def f(m):
        X=xb(m,175)
        return np.mean([any(q[1]==c and p[0]<q[0]<=p[0]+W for q in m["me"]) for p in X]) if X else None
    return f
for c in C[1:]: rep(f"after own xbow, {c} within 10s",follow(c,10))
def follow_lane(m):
    X=xb(m,175);v=[]
    for p in X:
        for q in m["me"]:
            if p[0]<q[0]<=p[0]+10 and q[1] in("knight","archers","skeletons","electro-spirit","tesla"): v.append(abs(q[2]-p[2])<5 and q[3]<21.5)
    return np.mean(v) if v else None
rep("troops <10s after xbow beside/in front of it",follow_lane)
rep("elixir spent 10s after xbow",lambda m:np.mean([sum(COST[q[1]] for q in m["me"] if p[0]<q[0]<=p[0]+10) for p in xb(m,170)]) if xb(m,170) else None)
rep("tesla within 15s before/after xbow",lambda m:np.mean([any(q[1]=="tesla" and abs(q[0]-p[0])<=15 for q in m["me"]) for p in xb(m)]) if xb(m) else None)
# gaps
def gaps(m,W=180):
    t=[0]+[p[0] for p in m["me"] if p[0]<W]; return np.diff(t)[1:]
rep("share gaps <=1.5 s",lambda m:np.mean(gaps(m)<=1.5)); rep("share gaps >=8 s",lambda m:np.mean(gaps(m)>=8)); rep("max gap",lambda m:np.max(gaps(m)) if m["end"]>170 else None)
# back plays
bk=lambda p:p[3]>=27 and p[1] in("knight","archers","skeletons","electro-spirit")
rep("back plays /180 s",lambda m:sum(bk(p) for p in m["me"] if p[0]<180) if m["end"]>170 else None)
rep("  of them after 30 s",lambda m:sum(bk(p) for p in m["me"] if 30<p[0]<180) if m["end"]>170 else None)
rep("first play time",lambda m:m["me"][0][0])
for i in range(3):
    print("play",i+1,"hum",[(k,round(v/len(H)*100)) for k,v in collections.Counter((m["me"][i][1],"back" if m["me"][i][3]>=27 else "mid" if m["me"][i][3]>=20.5 else "front") for m in H if len(m["me"])>i).most_common(7)]," ag",[(k,round(v/len(A)*100)) for k,v in collections.Counter((m["me"][i][1],"back" if m["me"][i][3]>=27 else "mid" if m["me"][i][3]>=20.5 else "front") for m in A).most_common(7)])
# pairs within 3s
def pairs(ms):
    c=collections.Counter();N=0
    for m in ms:
        ps=[p for p in m["me"] if p[0]<180];N+=len(ps)
        for p,q in zip(ps,ps[1:]):
            if q[0]-p[0]<=3: c[tuple(sorted((p[1],q[1])))]+=1
    return c,N
ch,nh=pairs(H);ca,na=pairs(A);print("pairs per 100 plays: total hum %.1f ag %.1f"%(100*sum(ch.values())/nh,100*sum(ca.values())/na))
for k in sorted(set(ch)|set(ca),key=lambda k:-abs(ch[k]/nh-ca[k]/na))[:14]: print("   ",k,"hum %.2f ag %.2f (n %d)"%(100*ch[k]/nh,100*ca[k]/na,ca[k]))
