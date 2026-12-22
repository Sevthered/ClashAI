from lib import *
# list example stretches: >=6s of such state
for m in pickle.load(open(P+"ag.pkl","rb")):
    if m["run"] not in("auto26","auto27"): continue
    s=None
    for a in m["rows"]:
        rd=a["reads"];ok=20<=rd["t_sec"]<120 and "x_bow" in rd["hand"] and (rd["elixir"] or 0)>=6 and max([u[3] for u in rd["units"] if u[1]==1] or [0])<=13 and not a["decision"]["play"]
        if ok and s is None: s=a
        if not ok and s is not None:
            if rd["t_sec"]-s["reads"]["t_sec"]>=6: print(m["run"],m["n"],"t%.0f-%.0f"%(s["reads"]["t_sec"],rd["t_sec"]),"host %.1f"%s["t_host"],"el",s["reads"]["elixir"],"->",rd["elixir"],"then",a["decision"].get("card"))
            s=None
