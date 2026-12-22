from lib import *
H=human(); print(len(H),"min elixir after play pct",np.percentile([h["mn"] for h in H],[1,5,25,50,75]))
print("dup tags",len(H)-len({h["raw"]["tag"] for h in H}), collections.Counter(h["raw"]["league"] for h in H), "win",np.mean([h["crowns"][0]>h["crowns"][1] for h in H]))
print("end",np.percentile([h["end"] for h in H],[5,25,50,75,95]))
print("levels", np.mean([[l for _,l in h["raw"]["mdeck"]] for h in H]), collections.Counter(c for h in H[:500] for c,_ in h["raw"]["mdeck"]).most_common(14))
A={k:agent(v) for k,v in dict(d4=["auto23","auto24","auto26","auto27"],new=["auto24","auto26","auto27"],a25=["auto25"]).items()}
def per(M,T0,T1):
    # restrict to matches lasting to T1
    M=[m for m in M if m["end"]>=T1-6]
    R={}
    R["n"]=(len(M),0,0)
    for c in C:
        v=[sum(1 for p in m["me"] if p[1]==c and T0<=p[0]<T1) for m in M]; R[c]=(np.mean(v),*boot(v))
    v=[sum(1 for p in m["me"] if T0<=p[0]<T1) for m in M];R["all"]=(np.mean(v),*boot(v))
    v=[sum(COST[p[1]] for p in m["me"] if T0<=p[0]<T1) for m in M];R["elixir"]=(np.mean(v),*boot(v))
    v=[np.nanmean([p[4] for p in m["me"] if T0<=p[0]<T1] or [np.nan]) for m in M];R["el@play"]=(np.nanmean(v),*boot(v))
    for c in C:
        v=[np.nanmean([p[4] for p in m["me"] if p[1]==c and T0<=p[0]<T1] or [np.nan]) for m in M];R["el@"+c]=(np.nanmean(v),*boot(v))
    return R
for T0,T1 in ((0,60),(60,120),(120,180),(0,180)):
    print("==",T0,T1); cols={"hum":per(H,T0,T1),**{k:per(v,T0,T1) for k,v in A.items()}}
    for k in cols["hum"]: print("%-16s"%k,"  ".join("%s %.2f[%.2f,%.2f]"%(n,*c[k]) for n,c in cols.items()))
