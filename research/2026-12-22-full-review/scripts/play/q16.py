from lib import *
CU=cards_units();norm=lambda c:c.replace("p.e.k.k.a","pekka").replace(".","")
H=human(999);A=[m for m in agent(["auto23","auto24","auto26","auto27"]) if "odeck" in m["m"]]
for m in A: m["m"]["odeck"]=[(norm(c),l) for c,l in m["m"]["odeck"]]
def inhand(me,c,t):
    b=[p[1] for p in me if p[0]<t]
    if c in b: return len(b)-1-max(i for i,x in enumerate(b) if x==c)>=4
    return True if len(set(b))>=7 else None if len(set(b))<4 else None
G=[("witch",),("wizard",),("musketeer","electro-wizard","magic-archer","dart-goblin","princess","ice-wizard","firecracker"),("witch","wizard","musketeer","electro-wizard","magic-archer","dart-goblin","princess","ice-wizard","firecracker"),("barbarians","minion-horde","goblin-gang","royal-hogs","minions"),("hog-rider","giant","royal-giant","balloon","pekka","prince","mega-knight","mini-pekka","valkyrie","dark-prince","baby-dragon"),("skeleton-army","goblin-barrel")]
for card in("fireball","tesla","the-log"):
  for g in G:
    out=[]
    for ms,ag in((H,0),(A,1)):
        per=[]
        for m in ms:
            ev=[(e[0],norm(e[1])) for e in (oppevents(m["m"],CU) if ag else [(p[0],p[1]) for p in m["op"]])]
            k=n=0
            for t,c in ev:
                if c not in g or inhand(m["me"],card,t) is not True: continue
                n+=1;k+=any(p[1]==card and t<=p[0]<=t+8 for p in m["me"])
            if n: per.append((k,n))
        per=np.array(per,float);r=np.random.default_rng(0);b=[]
        for _ in range(500):
            s=per[r.integers(0,len(per),len(per))];b.append(s[:,0].sum()/s[:,1].sum())
        out.append("%.0f%% [%.0f,%.0f] n%d/m%d"%(100*per[:,0].sum()/per[:,1].sum(),*(100*np.percentile(b,[2.5,97.5])),per[:,1].sum(),len(per)))
    print(card,"in hand, played <=8 s after",g[0]+("+%d"%(len(g)-1) if len(g)>1 else ""),"| hum",out[0],"| ag",out[1])
print("agent fireballs: enemy reads within 3 tiles of aim (that read), names, towers")
c=collections.Counter()
for m in A:
    for a in m["m"]["rows"]:
        d=a["decision"]
        if d["play"] and a.get("accepted") and d["card"]=="fireball":
            x,y=d["x"]*18,d["y"]*32;u=[(q[0]) for q in a["reads"]["units"]+a["reads"].get("held_units",[]) if q[1]==1 and np.hypot(q[2]-x,q[3]-y)<=3]
            tw=[i for i,(tx,ty) in enumerate(((3.5,6.5),(14.5,6.5),(9,3))) if np.hypot(tx-x,ty-y)<3.3]
            hp=[a["tower_frac"][4+i] if i<2 else a["tower_frac"][3] for i in tw]
            print(m["m"]["run"],m["m"]["n"],"t%.0f"%a["reads"]["t_sec"],"el",a["reads"]["elixir"],"(%.1f,%.1f)"%(x,y),"p%.2f"%d["p_gate"],d.get("rule",""),"near",u,"tower hp",hp)
