import json,pickle,datetime as dt,re
R="/Users/sebastian/ClashAI/"
off={16:0,14:2,11:5,8:8,6:10}
B=[json.loads(l) for l in open(R+"data/live_logs/battlelog.jsonl")]
tm=lambda b: dt.datetime.strptime(b["battleTime"],"%Y%m%dT%H%M%S.%fZ").replace(tzinfo=dt.timezone.utc).timestamp()
key=lambda n:n.lower().replace(".","").replace(" ","-")
BB=sorted([(tm(b),b) for b in B],key=lambda z:z[0])
out=[]
for run in ["auto23","auto24","auto25","auto26","auto27"]:
    cur=None;n=0
    for l in open(R+f"data/live_logs/{run}.jsonl"):
        r=json.loads(l)
        if r.get("event")=="match_start": cur=dict(run=run,t0=r["time"],rows=[])
        elif r.get("event")=="match_end" and cur:
            n+=1; cur["n"]=n; cur["t1"]=r["time"]; 
            c=[(abs(t-cur["t1"]),b) for t,b in BB if cur["t0"]+20<t<cur["t1"]+20]
            if len(cur["rows"])>20:
                cur["bl"]=min(c,key=lambda z:z[0])[1] if c else None
                out.append(cur)
            cur=None
        elif "decision" in r and cur is not None: cur["rows"].append(r)
for m in out:
    b=m["bl"]
    if b:
        t,o=b["team"][0],b["opponent"][0]
        m["crowns"]=(t["crowns"],o["crowns"]); m["odeck"]=[(key(c["name"]),c["level"]+off.get(c["maxLevel"],0)) for c in o["cards"]]
        m["mlv"]=sum(c["level"]+off.get(c["maxLevel"],0) for c in t["cards"])/8; m["olv"]=sum(l for _,l in m["odeck"])/8
        m["ph"]=(t.get("princessTowersHitPoints"),o.get("princessTowersHitPoints"),t["kingTowerHitPoints"],o["kingTowerHitPoints"]); m["leak"]=(t["elixirLeaked"],o["elixirLeaked"]); m["bt"]=b["battleTime"]
    ps=[r for r in m["rows"] if r["decision"]["play"]]
    print(m["run"],m["n"],len(m["rows"]),"plays",len(ps),"acc",sum(bool(r.get("accepted")) for r in ps),"dur %.0f"%m["rows"][-1]["reads"]["t_sec"],"thost %.0f-%.0f"%(m["rows"][0]["t_host"],m["rows"][-1]["t_host"]),m.get("crowns"),m.get("bt"), "lv %.1f"%m["olv"] if b else "NO BL", m.get("ph"))
pickle.dump(out,open("ag.pkl","wb"))
