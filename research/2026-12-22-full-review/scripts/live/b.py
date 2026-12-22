import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
import calendar,time,re
from collections import Counter
B=[json.loads(l) for l in open('/Users/sebastian/ClashAI/data/live_logs/battlelog.jsonl')]
def bt(b): return calendar.timegm(time.strptime(b['battleTime'][:15],'%Y%m%dT%H%M%S'))
norm=lambda s:re.sub('[^a-z]','',s.lower())
COST={"x_bow":6,"tesla":4,"knight":3,"archers":3,"fireball":4,"skeletons":1,"electro_spirit":1,"the_log":2}
for m in allm():
    R=m['recs'];
    st=m['ev'][0]['time'];en=st+R[-1]['t_host']-R[0]['t_host']
    b=min(B,key=lambda b:abs(bt(b)-en))
    off=round(bt(b)-en)
    ok=abs(off)<60
    deck=[norm(c['name']) for c in b['opponent'][0]['cards']] if ok else []
    res=(b['team'][0]['crowns'],b['opponent'][0]['crowns']) if ok else None
    f=R[-1]['tower_frac'];mine=(sum((x or 0)==0 for x in f[4:6]),sum(x==0 for x in f[1:3]))
    # revivals
    rev=[]
    for i in range(6):
        prev=None
        for r in R:
            x=r['tower_frac'][i]
            if prev is not None and x is not None and x-prev>0.05: rev.append((i,round(r['reads']['t_sec']),round(prev,2),round(x,2)))
            prev=x
    siege=[(round(r['reads']['t_sec'],1),r['decision']['threat'],r['decision'].get('card')) for r in R if r['decision'].get('rule')=='threat']
    print(m['run'],m['n'],'off',off,'result',res,'tracked crowns',mine,'MISMATCH' if ok and res!=mine else '','rev',rev)
    if siege: print('   siege in deck',[d for d in deck if d in('xbow','mortar')],deck,siege[:4])
    # elixir check
    for i,r in enumerate(R):
        d=r['decision']
        if not d['play'] or 'accepted' not in r: continue
        e0=r['reads']['elixir']
        nxt=[x['reads']['elixir'] for x in R[i+1:i+3]]
        nxt=[x for x in nxt if x is not None]
        if e0 is None or not nxt: continue
        c=COST[d['card']]
        # expected after: e0-c + regen (<=2)
        spent=min(nxt[:1])<=e0-c+2 and min(nxt[:1])<e0+ (0 if c>1 else 1)
        if r['accepted']!=spent and not (r['accepted'] and c==1): print('   line',r['_line'],'t %.1f'%r['reads']['t_sec'],d['card'],'acc',r['accepted'],'el',e0,'->',nxt,'xy',round(d['x']*18,1),round(d['y']*32,1),d.get('rule'),'hand',r.get('confirm_hand'))
        elif not r['accepted']: print('   UNC line',r['_line'],'t %.1f'%r['reads']['t_sec'],d['card'],'el',e0,'->',nxt,'xy',round(d['x']*18,1),round(d['y']*32,1),d.get('rule')) if m['n']!=4 or r['reads']['t_sec']<291 else None
