from lib import *
A=[m for m in pickle.load(open(P+"ag.pkl","rb")) if m["run"]!="auto25" and m.get("bl")]
W=lambda m:np.sign(m["crowns"][0]-m["crowns"][1])
d=np.array([m["olv"]-m["mlv"] for m in A]);w=np.array([W(m) for m in A])
print("n",len(A),"W/L/D",(w>0).sum(),(w<0).sum(),(w==0).sum(),"lvl diff win %.2f loss %.2f"%(d[w>0].mean(),d[w<0].mean()))
r=np.random.default_rng(0);b=[(lambda i:d[i][w[i]>0].mean()-d[i][w[i]<0].mean())(r.integers(0,len(d),len(d))) for _ in range(2000)];print("diff CI",np.percentile(b,[2.5,97.5]).round(2))
for lo,hi in((-2,0),(0,.4),(.4,2)):
    k=(d>=lo)&(d<hi)&(w!=0);print("opp-mine in [%g,%g)"%(lo,hi),"win",(w[k]>0).sum(),"of",k.sum())
import math
print("losses new3 lvl diff",[(m["run"],m["n"],round(m["olv"]-m["mlv"],1)) for m in A if m["run"]!="auto23" and W(m)<0])
# x-bow by 120 vs result
x=np.array([sum(1 for q in m["rows"] if q["decision"]["play"] and q.get("accepted") and q["decision"]["card"]=="x_bow" and q["reads"]["t_sec"]<120) for m in A])
print("xbows <120: win %.2f loss %.2f"%(x[w>0].mean(),x[w<0].mean()),"win rate with 0:",(w[x==0]>0).mean(),(x==0).sum(),"with >=1",(w[x>0]>0).mean(),(x>0).sum())
b=[(lambda i:(w[i][x[i]>0]>0).mean()-(w[i][x[i]==0]>0).mean())(r.integers(0,len(d),len(d))) for _ in range(2000)];print("  diff CI",np.nanpercentile(b,[2.5,97.5]).round(2))
H=human(999);hw=np.array([m["crowns"][0]>m["crowns"][1] for m in H]);k=np.array([m["end"]>120 for m in H]);hx=np.array([sum(1 for q in m["me"] if q[1]=="x-bow" and q[0]<120) for m in H])
for n in range(5): q=k&(hx==n);print("human xbows<120 =",n,"n",q.sum(),"win %.2f"%hw[q].mean())
# enemy crowns/ tower damage dealt
m=next(m for m in A if m["run"]=="auto26" and m["n"]==5)
for q in m["rows"]:
    t=q["reads"]["t_sec"]
    if 280<=t<=300: print("%.1f"%t,q["reads"]["tower_hp"],q["reads"]["elixir"],q["decision"].get("card",""),end=" | ")
print()
# last 25 s of a 300 s OT: human card mix, fireball target
f=lambda ms:collections.Counter(p[1] for m in ms for p in m["me"] if 275<=p[0]<300)
E=[m for m in H if m["end"]>290]; c=f(E);print("human t275-300 plays/match",{k:round(v/len(E),2) for k,v in c.items()},"n",len(E))
ft=[p for m in E for p in m["me"] if p[1]=="fireball" and 275<=p[0]<300 and p[2] is not None]
print(" human fireballs then: in enemy half y<11 %.2f of %d"%(np.mean([p[3]<11 for p in ft]),len(ft)))
AA=[m for m in agent(["auto23","auto24","auto26","auto27"]) if m["end"]>285];c=f(AA);print("agent",{k:round(v/len(AA),2) for k,v in c.items()},"n",len(AA))
# fireball at 6.5,5.5
al=[p for m in H for p in m["me"] if p[1]=="fireball" and p[2] is not None];print("human fireball at (6-7,5-6) share all times %.4f n %d; y<4.6 near king %.4f"%(np.mean([abs(min(p[2],18-p[2])-6.5)<.6 and abs(p[3]-5.5)<.6 for p in al]),len(al),np.mean([p[3]<4.6 for p in al])))
aa=[(p,m) for m in agent(["auto23","auto24","auto26","auto27"]) for p in m["me"] if p[1]=="fireball"];print("agent",sum(abs(min(p[2],18-p[2])-6.5)<.6 and abs(p[3]-5.5)<.6 for p,_ in aa),"of",len(aa))
