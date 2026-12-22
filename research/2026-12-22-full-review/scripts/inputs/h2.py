from dl import *
import datetime as dt,bisect,collections
b=json.loads(open('data/live_logs/battlelog.jsonl').readlines()[-1]); print([(c['name'],c['level']+16-c['maxLevel']) for c in b['team'][0]['cards']]); 
S=np.arange(0,len(L),2); L2=[L[i] for i in S]; al2=al[S]
bb=pickle.load(open(R+'lbase.pkl','rb')); base=tuple(a[S] for a in bb); f=lambda b,k:tuple(a[k] for a in b)
# forms
def rowf(x,form):
    sf=pol.slot_form.copy(); sf[pol.slot_of_bab['knight']]=form
    tok,mask,sc=OC.to_tokens(x['bs'],pol.E.MAX_U); return pol.policy.row(tok,mask,sc,x['past'],pol.slot_card,sf)
r=run(pol,[rowf(x,0) for x in L2],al2); cmp('G my Knight fed as base (truth), not hero',base,r,al2)
# names on official decks
tm=lambda b: dt.datetime.strptime(b["battleTime"],"%Y%m%dT%H%M%S.%fZ").replace(tzinfo=dt.timezone.utc).timestamp()
B=sorted((tm(b),[c['name'] for c in b['opponent'][0]['cards']]) for b in map(json.loads,open('data/live_logs/battlelog.jsonl')))
decks={}
for tag in('auto25','auto26','auto27'):
    m=0
    for l in open(f'data/live_logs/{tag}.jsonl'):
        e=json.loads(l)
        if e.get('event')=='match_start':
            m+=1; k=bisect.bisect_left([x[0] for x in B],e['time'])
            if k<len(B) and B[k][0]-e['time']<420: decks[tag,m]=set(B[k][1])
print(len(decks),collections.Counter(c for d in decks.values() for c in d).most_common(25))
ID=vocab._ID
def ren(x):
    d=decks.get((x['tag'],x['m'])); bs=x['bs']
    if not d: return bs,0
    en=[u for u in bs.units if u.side==1]; cnt=collections.Counter(vocab.UNIT_VOCAB[u.cls] for u in en); out=[];n=0
    for u in bs.units:
        nm=vocab.UNIT_VOCAB[u.cls]; new=None
        if u.side==1:
            near=lambda c,r=5:any(v.cls==ID[c] and np.hypot((u.x-v.x)*18,(u.y-v.y)*32)<r for v in en)
            if nm=='skeletons' and 'Skeletons' not in d:
                src=[c for c in('Witch','Tombstone','Skeleton Barrel','Skeleton Army','Graveyard') if c in d]
                if 'Witch' in src and near('witch'): new='witch'
                elif 'Tombstone' in src and near('tombstone'): new='tombstone'
                elif 'Skeleton Army' in src: new='skeleton_army'
                elif src and src[0] in('Skeleton Barrel','Tombstone','Witch'): new={'Skeleton Barrel':'skeleton_barrel','Tombstone':'tombstone','Witch':'witch'}[src[0]]
            elif nm=='minions' and 'Minion Horde' in d and 'Minions' not in d: new='minion_horde'
            elif nm=='goblins' and 'Goblin Gang' in d and not ({'Goblins','Goblin Barrel','Goblin Drill'}&d): new='goblin_gang'
            elif nm=='spear_goblins':
                c=[a for a,b_ in(('goblin_gang','Goblin Gang'),('goblin_hut','Goblin Hut'),('goblin_giant','Goblin Giant')) if b_ in d]
                if c and 'Spear Goblins' not in d: new=c[0]
            elif nm=='musketeer' and 'Three Musketeers' in d: new='three_musketeers'
            elif nm=='bats' and 'Night Witch' in d and 'Bats' not in d: new='night_witch'
            elif nm=='barbarians' and 'Barbarians' not in d and 'Barbarian Barrel' not in d:
                c=[a for a,b_ in(('battle_ram','Battle Ram'),('barbarian_hut','Barbarian Hut')) if b_ in d]; new=c[0] if c else None
            elif nm=='fire_spirit' and 'Furnace' in d and 'Fire Spirit' not in d: new='furnace'
        if new: u=rep(u,cls=ID[new]); n+=1
        out.append(u)
    return rep(bs,units=tuple(out)),n
P=[ren(x) for x in L2]; k=np.array([n>0 for _,n in P]); print('enemy tokens renamed',sum(n for _,n in P)/sum(u.side==1 for x in L2 for u in x['bs'].units),'states',k.mean(),k.sum())
r=run(pol,[row_ for row_ in (torow(pol,b,x['past']) for (b,_),x in zip(P,L2))],al2); cmp('H enemy bodies named by card (training way)',base,r,al2); cmp('H   affected states',f(base,k),f(r,k),al2[k])
