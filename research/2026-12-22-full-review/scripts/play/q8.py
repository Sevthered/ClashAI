from lib import *
A=pickle.load(open(P+"ag.pkl","rb"))
CO={"x_bow":6,"tesla":4,"knight":3,"archers":3,"fireball":4,"skeletons":1,"electro_spirit":1,"the_log":2}
def run(runs,verbose=False):
    tot=collections.Counter();per=[];ps=[];eltimes=[]
    for m in A:
        if m["run"] not in runs or (m["run"],m["n"])==("auto23",10): continue
        R=m["rows"];T=np.array([r["reads"]["t_sec"] for r in R]);c=collections.Counter()
        for i in range(1,len(R)):
            for k in(1,2):
                a,b=R[i-1]["tower_frac"][k],R[i]["tower_frac"][k]
                if a is None or b is None or b>=a or a-b<0.01: continue
                # state over the 3 s before the drop: seconds in which a defence troop/tesla was affordable + in hand and not played
                w=[r for r in R[max(0,i-8):i] if T[i]-3<=r["reads"]["t_sec"]<=T[i]]
                pl=any(r["decision"]["play"] and r.get("accepted") for r in w)
                af=lambda r:any(h in("knight","archers","tesla") and r["reads"]["ready"][j] and (r["reads"]["elixir"] or 0)>=CO[h] for j,h in enumerate(r["reads"]["hand"]))
                afc=lambda r:any(h in("skeletons","electro_spirit","the_log") and r["reads"]["ready"][j] and (r["reads"]["elixir"] or 0)>=CO[h] for j,h in enumerate(r["reads"]["hand"]))
                n=len(w) or 1;e=[u for r in w for u in r["reads"]["units"] if u[1]==1 and u[3]>17 and (u[2]<9)==(k==1)]
                s="played <3 s" if pl else "body affordable, waited" if sum(map(af,w))>=n*.5 else "only cheap affordable, waited" if sum(map(afc,w))>=n*.5 else "nothing affordable"
                c[s]+=a-b
                if not e: c["(no enemy read in that half-lane)"]+=a-b
                if s.startswith("body"): ps+=[r["decision"]["p_gate"] for r in w]
        per.append(c);tot.update(c)
    S=sum(v for k,v in tot.items() if k[0]!="(")
    print(runs,"matches",len(per),"princess HP lost per match %.2f towers"%(S/len(per)))
    for k,v in tot.most_common():
        r=np.random.default_rng(0);b=[]
        for _ in range(1000):
            q=[per[j] for j in r.integers(0,len(per),len(per))];d=sum(v2 for x in q for k2,v2 in x.items() if k2[0]!="(");b.append(sum(x[k] for x in q)/d)
        print("   %-34s %.0f%% [%.0f,%.0f]"%(k,100*v/S,*(100*np.percentile(b,[2.5,97.5]))))
    print("   gate on waits with a body affordable, tower losing HP: pct10/25/50/75/90",np.percentile(ps,[10,25,50,75,90]).round(2),"n",len(ps))
run(["auto23","auto24","auto26","auto27"]);run(["auto24","auto26","auto27"]);run(["auto25"])
