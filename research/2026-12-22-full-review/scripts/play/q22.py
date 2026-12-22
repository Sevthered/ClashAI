from lib import *
# response time to a hog / ram / royal hogs / balloon: human tick->tick ; agent first read -> decision
CU=cards_units();norm=lambda c:c.replace("p.e.k.k.a","pekka").replace(".","")
H=human(999);A=[m for m in agent(["auto23","auto24","auto26","auto27"]) if "odeck" in m["m"]]
for m in A: m["m"]["odeck"]=[(norm(c),l) for c,l in m["m"]["odeck"]]
for G in(("hog-rider",),("hog-rider","ram-rider","battle-ram","royal-hogs","mini-pekka","prince","dark-prince","elite-barbarians")):
  for ag,ms in((0,H),(1,A)):
    v=[]
    for m in ms:
        w=[]
        for e in(oppevents(m["m"],CU) if ag else [(p[0],p[1],p[2],p[3]) for p in m["op"]]):
            if e[1] not in G or e[3] is None or not 10<e[3]<17.5: continue
            r=[p[0]-e[0] for p in m["me"] if e[0]-.01<=p[0]<=e[0]+8 and p[1] in("tesla","knight","skeletons","archers","electro-spirit","the-log")]
            if r: w.append(r[0])
        if w: v.append(np.mean(w))
    print(G[0],len(G),"ag" if ag else "hum","mean first answer s %.2f"%np.mean(v),boot(v,500).round(2),"matches",len(v))
# decision->visible: tesla first own read after decision
d=[]
for m in A:
    R=m["m"]["rows"]
    for i,r in enumerate(R):
        q=r["decision"]
        if q["play"] and r.get("accepted") and q["card"]=="tesla":
            for s in R[i+1:i+12]:
                if any(u[0]=="tesla" and u[1]==0 and abs(u[2]-q["x"]*18)<1.5 and abs(u[3]-q["y"]*32)<2 for u in s["reads"]["units"]): d.append(s["t_host"]-r["t_host"]);break
print("tesla decision -> first own read (upper bound of landing) s",np.percentile(d,[10,25,50,75,90]).round(2),len(d))
