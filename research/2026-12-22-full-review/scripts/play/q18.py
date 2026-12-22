from lib import *
raw=[m for m in pickle.load(open(P+"ag.pkl","rb")) if m["run"]!="auto25"]
print("fireball tower damage")
for m in raw:
    R=m["rows"]
    for i,r in enumerate(R):
        d=r["decision"]
        if d["play"] and r.get("accepted") and d["card"]=="fireball" and d["y"]*32<10:
            k=4 if d["x"]<.5 else 5;h=[(q["reads"]["t_sec"],q["reads"]["tower_hp"][k]) for q in R[i:i+12] if q["reads"]["tower_hp"][k]]
            dr=[a[1]-b[1] for a,b in zip(h,h[1:])]
            print(m["run"],m["n"],"%.0f"%r["reads"]["t_sec"],(round(d["x"]*18,1),round(d["y"]*32,1)),"drops",[x for x in dr if x>0],end=" ; ")
print()
H=human(999);A=agent(["auto23","auto24","auto26","auto27"])
He=[m for m in H if 165<m["end"]<182.5 and m["crowns"][0]!=m["crowns"][1]];Ae=[m for m in A if 172<m["end"]<182.5 and m["crowns"] and m["crowns"][0]!=m["crowns"][1]]
def st(ms,win,a=150,b=180):
    ms=[m for m in ms if (m["crowns"][0]>m["crowns"][1])==win];o=[]
    for m in ms:
        ps=[p for p in m["me"] if a<=p[0]<b]
        o.append((sum(p[1]=="x-bow" for p in ps),sum(p[1]=="fireball" and p[3] is not None and p[3]<11 for p in ps),len(ps),sum(p[1] in("knight","skeletons","electro-spirit","archers") and p[3] is not None and p[3]<15 for p in ps)))
    o=np.array(o,float);return "n%d xbow %.2f %s fireball-in-enemy-half %.2f %s plays %.1f troops past river %.2f"%(len(o),o[:,0].mean(),boot(o[:,0],500).round(2),o[:,1].mean(),boot(o[:,1],500).round(2),o[:,2].mean(),o[:,3].mean())
for w in(False,True): print("reg-time","WINNER" if w else "LOSER","last 30 s\n  hum",st(He,w),"\n  ag ",st(Ae,w))
