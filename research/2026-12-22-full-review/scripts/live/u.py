import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
m=[m for m in load('auto27') if m['n']==1][0]
print([(round(r['reads']['t_sec'],1),r['reads']['tower_hp'][0]) for r in m['recs'] if 134<r['reads']['t_sec']<157])
# UNREAD king etc. siege reserve/ threats: own units flipped? namer renames to siege/wincon
from collections import Counter
c=Counter()
for m in load('auto27'):
    for r in m['recs']:
        for a,b in r.get('renamed',[]):
            if b in('x_bow','mortar','tesla','knight','archers','skeleton','electro_spirit') : c[(a,b)]+=1
print(c.most_common(12))
# phantom end plays & how long 'in battle' after hand gone
for m in allm():
    R=m['recs']; k=len(R)
    while k>0 and R[k-1]['reads']['elixir'] is None: k-=1
    if len(R)-k>=2: print(m['run'],m['n'],'end reads without elixir',len(R)-k,'over %.1fs'%(R[-1]['t_host']-R[k]['t_host']),'plays',sum(r['decision']['play'] for r in R[k:]),'accepted',sum(bool(r.get('accepted')) for r in R[k:]))
# wincon / threat firings
for m in allm():
    f=[(round(r['reads']['t_sec']),r['decision'].get('card'),r['decision'].get('wincon',[None])[0]) for r in m['recs'] if r['decision'].get('rule')=='wincon']
    if f: print(m['run'],m['n'],f)
