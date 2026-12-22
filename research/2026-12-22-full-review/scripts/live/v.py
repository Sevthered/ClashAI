import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
from collections import Counter
import calendar,time,re
norm=lambda s:re.sub('[^a-z]','',s.lower())
B=[json.loads(l) for l in open('/Users/sebastian/ClashAI/data/live_logs/battlelog.jsonl')]
bt=lambda b: calendar.timegm(time.strptime(b['battleTime'][:15],'%Y%m%dT%H%M%S'))
def deck(m):
    en=m['ev'][0]['time']+m['recs'][-1]['t_host']-m['recs'][0]['t_host']
    if m['run']=='auto27' and m['n']==4: en-=100
    b=min(B,key=lambda b:abs(bt(b)-en)); return ([norm(c['name']) for c in b['opponent'][0]['cards']],(b['team'][0]['crowns'],b['opponent'][0]['crowns'])) if abs(bt(b)-en)<15 else (None,None)
own=Counter()
for m in allm():
    if len(m['recs'])<100: continue
    d,res=deck(m)
    for r in m['recs']:
        if r['decision'].get('rule')=='wincon':
            w=norm(r['decision']['wincon'][0]); w={'royalhog':'royalhogs','hog':'motherwitch'}.get(w,w)
            if d and w not in d: print('FALSE WINCON',m['run'],m['n'],'L',r['_line'],'t %.0f'%r['reads']['t_sec'],r['decision']['wincon'],r['decision']['card'],'el',r['reads']['elixir'],d)
    if m['run']=='auto27' and m['n']==4: print('27m4',res,d)
    # reserve
    q=Counter(r['decision']['why'] for r in m['recs'])
    if q.get('reserve') or any(r['decision'].get('rule')=='reserve' for r in m['recs']):
        rr=[r for r in m['recs'] if r['decision'].get('rule')=='reserve']
        print('RESERVE',m['run'],m['n'],len(rr),'why',Counter(r['decision']['why'] for r in rr),'p>tau',sum(r['decision']['p_gate']>.65 for r in rr),'xbows',sum(r['decision'].get('card')=='x_bow' for r in m['recs'] if r['decision']['play']))
    # own units as enemies
    if d:
        for r in m['recs']:
            for u in r['reads']['units']:
                if u[1]==1: 
                    own['enemy']+=1
                    k={'x_bow':['xbow'],'tesla':['tesla'],'knight':['knight'],'archer':['archers']}.get(u[0])
                    if k and k[0] not in d: own[u[0]]+=1
print(own)
