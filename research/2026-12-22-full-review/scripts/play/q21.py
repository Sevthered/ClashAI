from lib import *
H=human(999)
y=[];l=[];nm=set();k=n=0;alt=collections.Counter();N=0
def inh(me,c,t):
    b=[p[1] for p in me if p[0]<t]
    return (len(b)-1-max(i for i,x in enumerate(b) if x==c)>=4) if c in b else len(set(b))>=7
for i,m in enumerate(H):
    for t,c,x,yy in m["op"]:
        if c!="goblin-barrel" or yy is None or yy<20: continue
        has=inh(m["me"],"the-log",t);n+=has
        for p in m["me"]:
            if p[1]=="the-log" and t<p[0]<=t+5 and p[2] is not None and abs(p[2]-x)<4: y.append(p[3]);l.append(p[0]-t);nm.add(i);k+=has;break
        if not has:
            N+=1;f=[p for p in m["me"] if t<p[0]<=t+3.5]
            for p in f[:1]: alt[(p[1],"at tower" if p[3] and p[3]>=20.5 and abs(p[2]-x)<4 else "elsewhere")]+=1
print("human Logs answering a Goblin Barrel n",len(y),"matches",len(nm),"y pct",np.percentile(y,[5,25,50,75,95]),"share y>=27: %.2f; 22-26: %.2f"%(np.mean(np.array(y)>=27),np.mean((np.array(y)>=22)&(np.array(y)<27))),"delay s",np.percentile(l,[10,25,50,75,90]).round(2),"log used when in hand %.2f"%(k/n))
print("barrel with no Log in hand",N,[(a,round(v/N,2)) for a,v in alt.most_common(8)],"none %.2f"%(1-sum(alt.values())/N))
A=agent(["auto23","auto24","auto26","auto27"])
rows=[r for m in A for r in m["m"]["rows"] if r["decision"]["play"] and r.get("accepted") and r["decision"]["card"]=="the_log" and r["reads"]["t_sec"]<180]
nb=[r for r in rows if r["decision"].get("rule")!="barrel"];hh=[p for m in H for p in m["me"] if p[1]=="the-log" and p[0]<180 and p[3]]
f=lambda v:[round(float(np.mean((v>=a)&(v<b))),2) for a,b in((0,17),(17,18.5),(18.5,22),(22,27),(27,33))]
print("log y bins <17,17-18.5,18.5-22,22-27,27+: hum",f(np.array([p[3] for p in hh])),"agent non-barrel",f(np.array([r["decision"]["y"]*32 for r in nb])),len(nb),"moved back by log_aim",np.mean(["log_aim_from" in r["decision"] for r in nb]).round(2),"model's own y",f(np.array([r["decision"].get("log_aim_from",r["decision"]["y"]*32) for r in nb])))
# execution lag: decision -> own troop first read near spot
