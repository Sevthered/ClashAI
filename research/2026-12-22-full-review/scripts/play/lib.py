import pickle,numpy as np,collections,os
P=os.path.dirname(os.path.abspath(__file__))+"/"
C=["x-bow","tesla","fireball","knight","archers","the-log","skeletons","electro-spirit"]
COST={"x-bow":6,"tesla":4,"knight":3,"archers":3,"fireball":4,"skeletons":1,"electro-spirit":1,"the-log":2}
K=lambda c:c.replace("_","-")
def rate(t): return 1/2.8 if t<120 else (1/1.4 if t<240 else 1/0.9333)
def gen(a,b):
    s=0;t=a
    for e in (120,240,1e9):
        if t<e and t<b: s+=(min(b,e)-t)*rate(t); t=min(b,e)
    return s
def human(maxt=180):
    H=pickle.load(open(P+"hum.pkl","rb"))
    out=[]
    for m in H:
        me=[(t,c,x,y) for t,s,c,x,y in m["ev"] if s and not c.startswith("@")]
        op=[(t,c,x,y) for t,s,c,x,y in m["ev"] if not s and not c.startswith("@")]
        el=5.;last=0.;L=[];mn=9;leak=0
        for t,c,x,y in me:
            r=el+gen(last,t); leak+=max(0,r-10); el=min(10,r); last=t; L.append((t,c,x,y,el)); mn=min(mn,el-COST.get(c,0)); el-=COST.get(c,0)
        out.append(dict(me=L,op=op,mn=mn,crowns=m["crowns"],odeck=[c for c,_ in m["odeck"]],raw=m,end=max(e[0] for e in m["ev"]) if m["ev"] else 0))
    return out
def agent(runs):
    A=pickle.load(open(P+"ag.pkl","rb")); out=[]
    for m in A:
        if m["run"] not in runs: continue
        L=[]
        for r in m["rows"]:
            d=r["decision"]
            if d["play"] and r.get("accepted"): L.append((r["reads"]["t_sec"],K(d["card"]),d["x"]*18,d["y"]*32,r["reads"]["elixir"] if r["reads"]["elixir"] is not None else np.nan))
        out.append(dict(me=L,m=m,crowns=m.get("crowns"),end=m["rows"][-1]["reads"]["t_sec"]))
    return out
def boot(vals,n=2000,f=np.nanmean,seed=0):
    v=np.asarray(vals,float); r=np.random.default_rng(seed); b=[f(v[r.integers(0,len(v),len(v))]) for _ in range(n)]
    return np.percentile(b,[2.5,97.5])
def simel(me,start=5.):
    el=start;last=0.;L=[];leak=0
    for p in me:
        t,c=p[0],p[1]
        if t<last: t=last
        r=el+gen(last,t); leak+=max(0,r-10); el=min(10,r); last=t; L.append(el); el-=COST[c]
    return L,leak
import sys
def cards_units():
    sys.path.insert(0,"/Users/sebastian/ClashAI"); os.chdir("/Users/sebastian/ClashAI")
    from pipeline.live.perception import game_data
    C_=game_data()["cards"]; return {k:set(v.get("units") or []) for k,v in C_.items()}
def deck_units(deck,CU):
    D={}
    for n in deck:
        k=n.replace("-","_"); c=CU.get(k) or CU.get(k.replace("the_","")) or CU.get(k.replace("_",""))
        D[n]=c or set()
    return D
def oppevents(m,CU,gap=5.0):
    """opponent card appearances: (t_first,card,x,y,n_reads). unit read first after >=gap s without that card's units"""
    D=deck_units([c for c,_ in m["odeck"]],CU); ev=[]
    last={c:-99 for c in D}; cur={}
    for r in m["rows"]:
        t=r["reads"]["t_sec"]
        for c,U in D.items():
            us=[u for u in r["reads"]["units"] if u[1]==1 and u[0] in U]
            if not us: continue
            if t-last[c]>gap: cur[c]=[t,c,us[0][2],us[0][3],0,r["t_host"]]; ev.append(cur[c])
            cur[c][4]+=1; last[c]=t
    return [e for e in ev if e[4]>=2]
