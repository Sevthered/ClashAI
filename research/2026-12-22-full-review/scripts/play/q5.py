from lib import *
CU=cards_units(); H=human(999)
A=agent(["auto23","auto24","auto26","auto27"])
S=[("hog-rider",),("balloon",),("giant",),("royal-giant",),("pekka",),("prince",),("mega-knight",),("goblin-barrel",),("skeleton-army",),("minion-horde",),("minions",),("barbarians",),("royal-hogs",),("ram-rider",),("battle-ram",),("witch",),("wizard",),("golem",),("sparky",),("skeleton-barrel",),("goblin-gang",),("mini-pekka",),("valkyrie",),("x-bow",),("mortar",),("miner",),("musketeer",),("baby-dragon",),("electro-giant",)]
def norm(c): return c.replace("p.e.k.k.a","pekka").replace(".","")
W=8
def resp(me,t,lead=0.0):
    r=[p for p in me if t+lead<=p[0]<=t+W]
    return r
def summ(rows):  # rows: list of (match,first latency or nan,resp list)
    n=len(rows)
    if n<4: return None
    ms=len({a for a,_,_ in rows}); lat=[l for _,l,_ in rows]
    f=collections.Counter(p[1] for _,_,r in rows for p in r[:1]); a=collections.Counter(c for _,_,r in rows for c in {p[1] for p in r})
    return "n%5d m%4d lat %.1f none %.0f%% el8 %.1f | any: %s"%(n,ms,np.nanmedian(lat),100*np.mean(np.isnan(lat)),np.mean([sum(COST[p[1]] for p in r) for _,_,r in rows])," ".join("%s %.0f"%({"x-bow":"XB","tesla":"TES","fireball":"FB","knight":"KN","archers":"AR","the-log":"LOG","skeletons":"SK","electro-spirit":"ES"}[c],100*a[c]/n) for c in C))
for s, in S:
    hr=[]
    for i,m in enumerate(H):
        for t,c,x,y in m["op"]:
            if norm(c)==s: r=resp(m["me"],t,0.3); hr.append((i,r[0][0]-t if r else np.nan,r))
    ar=[]
    for i,m in enumerate(A):
        if "odeck" not in m["m"] : continue
        m["m"]["odeck"]=[(norm(c),l) for c,l in m["m"]["odeck"]]
        for e in oppevents(m["m"],CU):
            if e[1]==s and e[3]<18: r=resp(m["me"],e[0],-0.05); ar.append((i,r[0][0]-e[0] if r else np.nan,r))
    print("%-16s HUM %s\n%-16s AG  %s"%(s,summ(hr),"",summ(ar)))
