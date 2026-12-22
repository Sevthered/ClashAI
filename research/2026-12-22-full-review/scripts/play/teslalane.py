from lib import *
CU=cards_units();norm=lambda c:c.replace("p.e.k.k.a","pekka").replace(".","")
H=human(999);A=[m for m in agent(["auto23","auto24","auto26","auto27"]) if "odeck" in m["m"]]
for m in A: m["m"]["odeck"]=[(norm(c),l) for c,l in m["m"]["odeck"]]
G=("hog-rider","royal-hogs","ram-rider","battle-ram","giant","royal-giant","balloon","mini-pekka","prince","dark-prince","skeleton-barrel","goblin-giant","electro-giant","golem")
for g in(G,("hog-rider",),("balloon",),("royal-hogs","ram-rider","battle-ram")):
  for nm,ms,ag in(("hum",H,0),("ag",A,1)):
    v=[];lat=[];ys=[]
    for i,m in enumerate(ms):
        ev=[(e[0],e[1],e[2],e[3]) for e in(oppevents(m["m"],CU) if ag else m["op"])]
        for t,c,x,y in ev:
            if norm(c) not in g or x is None or abs(x-9)<1.5: continue
            for p in m["me"]:
                if p[1]=="tesla" and t<=p[0]<=t+8: v.append((i,(p[2]-9)*np.sign(x-9)));lat.append(p[0]-t);ys.append(p[3]);break
    a=np.array(v)
    print(g[0],len(g),nm,"n",len(a),"toward-lane offset (tiles) mean %.2f"%a[:,1].mean(),"away side(<-0.4) %.0f%% centre %.0f%% toward 0.5-2.5 %.0f%% >2.5 %.0f%%"%tuple(100*np.mean(q) for q in(a[:,1]<-.4,abs(a[:,1])<=.4,(a[:,1]>.4)&(a[:,1]<=2.5),a[:,1]>2.5)),"y %.1f"%np.mean(ys),"y>=20.5 %.0f%%"%(100*np.mean(np.array(ys)>=20.5)),"lat %.1f"%np.median(lat))
