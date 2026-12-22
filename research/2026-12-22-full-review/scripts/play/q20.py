from lib import *
# wincon guard: what was forced, was Tesla affordable+in hand, and rule outcome
A=[m for m in pickle.load(open(P+"ag.pkl","rb"))]
for m in A:
    if m["run"]=="auto25": continue
    for r in m["rows"]:
        d=r["decision"]
        if d.get("rule")=="wincon" and d["play"] and r.get("accepted"):
            h=r["reads"]["hand"];e=r["reads"]["elixir"] or 0
            print(m["run"],m["n"],"t%.0f"%r["reads"]["t_sec"],"el",e,d["card"],"(%.0f,%.0f)"%(d["x"]*18,d["y"]*32),d["wincon"],"p%.2f"%d["p_gate"],"tesla in hand" if "tesla" in h else "","affordable" if "tesla" in h and e>=4 else "","deck ok" if any(d["wincon"][0].split("_")[0] in c for c,_ in m.get("odeck",[])) else "NOT IN DECK")
