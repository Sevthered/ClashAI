from lib import *
A=pickle.load(open(P+"ag.pkl","rb"))
for runs in (["auto23"],["auto24"],["auto25"],["auto26"],["auto27"]):
    c=collections.Counter();bar=[]
    for m in A:
        if m["run"] not in runs: continue
        for r in m["rows"]:
            d=r["decision"]
            if d["play"] and r.get("accepted"): c[(d.get("rule") if d.get("rule")!="reserve" else "model(reserve)") or "model", d["card"]]+=1
            if d.get("why")=="reserve": c[("BLOCKED","reserve")]+=1
            if "log_guard_blocked_cell" in d: c[("BLOCKED","log")]+=1
    t=collections.Counter()
    for (a,b),v in c.items(): t[a]+=v
    print(runs,dict(t)); print("    ",{k:v for k,v in c.items() if not k[0].startswith("model")})
print("barrel answers")
for m in A:
    has=[c for c,_ in m.get("odeck",[]) if "barrel" in c and c!="barbarian-barrel"]
    for r in m["rows"]:
        d=r["decision"]
        if d.get("rule")=="barrel" and d["play"] and r.get("accepted"):
            print(m["run"],m["n"],"t%.1f"%r["reads"]["t_sec"],"th%.1f"%r["t_host"],d["card"],"(%.1f,%.1f)"%(d["x"]*18,d["y"]*32),d.get("barrel"),"deck has:",has)
