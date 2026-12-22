from lib import *
A=[m for m in pickle.load(open(P+"ag.pkl","rb"))]
for runs in(["auto23","auto24","auto26","auto27"],["auto24","auto26","auto27"],["auto25"]):
    p=[];t9=[];S=0;per=[];wins=[]
    for m in A:
        if m["run"] not in runs: continue
        k=0
        for a,b in zip(m["rows"],m["rows"][1:]):
            rd=a["reads"]
            if not 20<=rd["t_sec"]<120 or "x_bow" not in rd["hand"] or rd["elixir"] not in(6,7): continue
            if max([u[3] for u in rd["units"]+rd.get("held_units",[]) if u[1]==1] or [0])>13: continue
            if a["decision"].get("why")=="reserve": S+=1
            p.append(a["decision"]["p_gate"]);k+=min(1.5,b["t_host"]-a["t_host"])
        per.append(k)
    p=np.array(p);print(runs,"reads",len(p),"sec/match %.1f"%np.mean(per),"gate pct 10/50/90/99/max",np.percentile(p,[10,50,90,99,100]).round(3),"share>=.65 %.3f >=.35 %.3f >=.2 %.3f"%((p>=.65).mean(),(p>=.35).mean(),(p>=.2).mean()),"reserve-blocked",S)
    # longest quiet example
