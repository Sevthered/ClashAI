import glob,gzip,json,sys,collections,random
fs=sorted(glob.glob('scratchpad/gauntlet/ext/corpus_il/all/*.json.gz')); random.seed(0); fs=random.sample(fs,500)
C=collections.Counter(); first={}
for f in fs:
    r=json.loads(gzip.open(f).read()); lv=r.get('levels',{}).get('towers',[11,11])
    for fr in r['frames'][::2]:
        th={t[0]:t[6]/(3052 if t[1]!='king' else 4824) for t in fr['towers']}
        for e in fr['entities']:
            C[(e[3],round(e[5]/th.get(e[0],1)/20)*20)]+=1
out=collections.defaultdict(dict)
for (n,h),c in C.items(): out[n][h]=c
json.dump({n:sorted(v.items(),key=lambda x:-x[1])[:6]+[('sum',sum(v.values()))] for n,v in out.items()},sys.stdout)
