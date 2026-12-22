from lib import *
A=agent(["auto23","auto24","auto26","auto27"])
D=[];mn=[]
for m in A:
    if m["m"]["run"]=="auto23" and m["m"]["n"]==10: continue
    L,_=simel(m["me"]); a=[p[4] for p in m["me"]]
    D+= [(s-b) for s,b in zip(L,a)]; mn.append(min(s-COST[p[1]] for s,p in zip(L,m["me"])))
print("agent sim-minus-read elixir",np.nanpercentile(D,[5,25,50,75,95]),np.nanmean(D),"mn",np.percentile(mn,[5,50,95]))
H=human()
# like-for-like: same simulator for both, t<180, matches lasting
def f(ms,g): 
    v=[np.mean([s for s,p in zip(simel(m["me"])[0],m["me"]) if p[0]<180 and g(p)] or [np.nan]) for m in ms]; return "%.2f [%.2f,%.2f]"%(np.nanmean(v),*boot(v))
for nm,g in [("all",lambda p:1)]+[(c,lambda p,c=c:p[1]==c) for c in C]:
    print("%-15s hum %s  agent %s  new3 %s"%(nm,f(H,g),f(A,g),f([m for m in A if m["m"]["run"]!="auto23"],g)))
def leak(ms): 
    v=[simel([p for p in m["me"] if p[0]<180])[1] for m in ms if m["end"]>174]; return "%.2f [%.2f,%.2f]"%(np.mean(v),*boot(v))
print("leak",leak(H),leak(A), "official leak agent",np.mean([m["m"]["leak"][0] for m in A if "leak" in m["m"]]),"opp",np.mean([m["m"]["leak"][1] for m in A if "leak" in m["m"]]))
# elixir trough: share of plays made leaving <1,<2
for th in (1,2,3):
    q=lambda ms:[np.mean([s-COST[p[1]]<th for s,p in zip(simel(m["me"])[0],m["me"]) if 15<p[0]<180]) for m in ms if sum(15<p[0]<180 for p in m["me"])>3]
    print("left <",th,"hum %.3f"%np.mean(q(H)),"agent %.3f"%np.mean(q(A)),boot(q(A)))
