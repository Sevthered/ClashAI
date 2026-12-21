import json, sys, glob, os, math
def load(d):
    rows=[json.loads(l) for l in open(d+"/matches.jsonl")]
    return {r["tag"]:(1 if r["outcome"]=="win" else .5 if r["outcome"]=="draw" else 0) for r in rows if not r.get("skipped")}
def cmp(a,b,label):
    A,B=load(a),load(b); k=sorted(set(A)&set(B))
    d=[A[t]-B[t] for t in k]; n=len(d); m=sum(d)/n
    sd=math.sqrt(sum((x-m)**2 for x in d)/(n-1)) if n>1 else 0
    se=sd/math.sqrt(n); bw=sum(1 for x in d if x>0); bl=sum(1 for x in d if x<0)
    print(f"{label:48s} n={n} {sum(A[t] for t in k)/n:.3f} vs {sum(B[t] for t in k)/n:.3f}  diff {m:+.3f} ±{1.96*se:.3f}  discordant {bw}/{bl}")
mode=sys.argv[1]
if mode=="panel":
    P="panel/overnight_"
    for t in ("0.35","0.5","0.65"):
        base=P+f"gen_sweep_d256x4_s0_t{t}"
        for ft in ("gen_ft_gen_d256x6_e12_s0_s0","gen_ft_gen_sweep_d256x4_s0_s0"):
            cmp(P+f"{ft}_t{t}",base,f"{ft[7:20]} t{t} vs base t{t}")
    cmp(P+"gen_ft_gen_d256x6_e12_s0_s0_t0.5",P+"gen_sweep_d256x4_s0_t0.65","ft d256x6 t0.5 vs LIVE base t0.65")
    cmp(P+"gen_ft_gen_d256x6_e12_s0_s0_t0.65",P+"gen_sweep_d256x4_s0_t0.65","ft d256x6 t0.65 vs LIVE base t0.65")
else:
    for d in sorted(glob.glob("noise/A*/")):
        if "A0" in d: continue
        cmp(d.rstrip("/"),"noise/A0_clean",os.path.basename(d.rstrip("/"))+" vs A0")
