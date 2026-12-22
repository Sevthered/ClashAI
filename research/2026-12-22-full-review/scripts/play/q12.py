from lib import *
# share of match time (30-180 s) with X-Bow in hand; and elixir while in hand (same elixir simulator for both; agent taps +1.0 s)
def series(me,shift=0.):
    me=[(p[0]+shift,p[1]) for p in me];ts=np.arange(30,175,.5);el=5.;last=0.;i=0;E=[];X=[];hist=[]
    for t in ts:
        while i<len(me) and me[i][0]<=t:
            el=min(10,el+gen(last,me[i][0]))-COST[me[i][1]];last=max(last,me[i][0]);hist.append(me[i][1]);i+=1
        E.append(min(10,el+gen(last,t)))
        k=[j for j,c in enumerate(hist) if c=="x-bow"]
        # in hand: unseen -> if all 7 others... unknown until 8 distinct; after a play returns once 4 later cards were played
        X.append((len(hist)-k[-1]-1>=4) if k else (len(set(hist))>=4 and np.nan if len(set(hist))<7 else True))
    return ts,np.array(E),np.array(X,float)
H=[m for m in human(999) if m["end"]>172];A=[m for m in agent(["auto23","auto24","auto26","auto27"]) if m["end"]>172 and (m["m"]["run"],m["m"]["n"])!=("auto23",10)]
def F(ms,shift,off):
    out=[]
    for m in ms:
        ts,E,X=series(m["me"],shift);k=X==1;E=E+off
        nx=sum(1 for p in m["me"] if p[1]=="x-bow" and 30<=p[0]<175)
        ts1=k&(ts<120)
        out.append((k.mean(),(k&(E>=6)).sum()*.5,(k&(E>=7.5)).sum()*.5,nx,(k&(E>=6)&(ts<120)).sum()*.5,sum(1 for p in m["me"] if p[1]=="x-bow" and 30<=p[0]<120)))
    return np.array(out,float)
h=F(H,0,.6);a=F(A,1.,.6)
for j,n in enumerate(["time share X-Bow known in hand","s in hand & el>=6","s in hand & el>=7.5","xbows 30-175","s in hand&el>=6, 30-120","xbows 30-120"]):
    print("%-34s hum %.2f %s ag %.2f %s"%(n,h[:,j].mean(),boot(h[:,j],500).round(2),a[:,j].mean(),boot(a[:,j]).round(2)))
r=np.random.default_rng(0);q=lambda v,i,j:v[:,i].sum()/v[:,j].sum()
for i,j,n in((3,1,"rate/s given in hand & el>=6 30-175"),(5,4,"  same 30-120")):
    b=[q(a[r.integers(0,len(a),len(a))],i,j) for _ in range(1000)];print(n,"hum %.3f ag %.3f"%(q(h,i,j),q(a,i,j)),np.percentile(b,[2.5,97.5]).round(3))
# agent, actual reads: x_bow in hand & elixir>=6 while in hand: top reasons
cnt=collections.Counter()
for m in A:
    for x in m["m"]["rows"]:
        rd=x["reads"]
        if "x_bow" in rd["hand"]:
            e=rd["elixir"] or 0; cnt["inhand"]+=1; cnt["<6"]+=e<6
            if e>=6:
                d=x["decision"];cnt["play "+(d.get("card") or "") if d["play"] else "wait"]+=1
print(cnt)
