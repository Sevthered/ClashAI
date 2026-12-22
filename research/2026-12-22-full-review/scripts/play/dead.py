"""human_xbow.py redone with the data_i orientation applied (all X-Bow decks)"""
import collections, glob, pyarrow.compute as pc, pyarrow.parquet as pq
SPELLS = {"fireball", "zap", "the-log", "arrows", "rocket", "lightning", "poison", "earthquake", "giant-snowball","barbarian-barrel", "goblin-barrel", "graveyard", "tornado", "freeze", "rage", "clone", "mirror", "void","goblin-curse", "royal-delivery", "vines", "miner", "goblin-drill", "skeleton-barrel", "party-rocket"}
base=lambda k:k
res=collections.Counter();mr=collections.defaultdict(collections.Counter);n=0
for f in sorted(glob.glob("/Users/sebastian/ClashAI/data/il_replay_1115/actions/*.parquet")):
    t=pq.read_table(f,columns=["replay_tag","replay_tick_20hz","side","kind","card_key","raw_x","raw_y","data_i"]);t=t.filter(pc.equal(t["kind"],"play_card"))
    xb=pc.unique(t.filter(pc.equal(t["card_key"],"x-bow"))["replay_tag"]);t=t.filter(pc.is_in(t["replay_tag"],value_set=xb)).to_pydict()
    by=collections.defaultdict(list)
    for tag,tk,s,c,x,y,di in zip(*[t[k] for k in ("replay_tag","replay_tick_20hz","side","card_key","raw_x","raw_y","data_i")]):
        if x is None: continue
        x,y=x/1000,y/1000
        if (s=="opponent")!=(di==1): x,y=18-x,32-y
        by[(tag,s)].append((tk,c,x,y))
    for k,acts in by.items():
        if not any(a[1]=="x-bow" for a in acts): continue
        n+=1;acts.sort();dead={}
        for tk,c,x,y in acts:
            L="L" if x<9 else "R"
            if c=="x-bow" and dead:
                w="pocket" if y<15 else("same dead" if L in dead else "other lane"); res[(w,len(dead))]+=1
            if c not in SPELLS and y<15 and L not in dead: dead[L]=tk
print(n,res)
for d in (1,2):
    T=sum(v for (w,k),v in res.items() if k==d); print(d,"down",T,{w:round(v/T,3) for (w,k),v in res.items() if k==d})
