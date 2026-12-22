from lib import *
A=pickle.load(open(P+"ag.pkl","rb"))
for m in A:
    if m["run"] not in("auto24","auto26","auto27") or m["crowns"][0]>=m["crowns"][1]: continue
    R=m["rows"];print("=====",m["run"],m["n"],m["crowns"],"opp lv %.1f mine %.1f"%(m["olv"],m["mlv"]),"final",m["ph"],[c for c in m["odeck"]])
    fall=[None]*3
    for i in range(3):
        for r in R:
            f=r["tower_frac"][i]
            if f is not None and f<=0: fall[i]=(r["reads"]["t_sec"],r["t_host"]);break
    efall=[next(((r["reads"]["t_sec"]) for r in R if r["tower_frac"][i] is not None and r["tower_frac"][i]<=0),None) for i in(3,4,5)]
    print("  my falls K,L,R",fall,"enemy falls",efall)
    for i,n in((1,"L"),(2,"R"),(0,"K")):
        s=[];prev=None
        for r in R:
            f=r["tower_frac"][i]
            if f is None: continue
            if prev is None or abs(f-prev)>0.02: s.append("%.0f:%.0f%%"%(r["reads"]["t_sec"],100*f)); prev=f
        print("   ",n," ".join(s))
