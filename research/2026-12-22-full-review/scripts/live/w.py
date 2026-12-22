import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
COST={"x_bow":6,"tesla":4,"knight":3,"archers":3,"fireball":4,"skeletons":1,"electro_spirit":1,"the_log":2}
n=k=0
for m in allm():
    R=m['recs']
    for i,r in enumerate(R):
        d=r['decision'];e=r['reads']['elixir']
        if e is not None and e>=2 and 'the_log' in r['reads']['hand'] and not d.get('rule'):
            n+=1
            if d['play'] and (d['card']=='the_log' or e-COST[d['card']]<2): k+=1
        if d.get('rule')=='barrel':
            pv=[(round(x['reads']['t_sec'],1),x['decision']['card'],x['reads']['elixir']) for x in R[max(0,i-4):i] if x['decision']['play']]
            if pv: print(m['run'],m['n'],'cast t %.1f'%r['reads']['t_sec'],'el',e,'plays just before',pv)
print('log in hand & affordable reads',n,'model spends the Log or its elixir',k,round(k/n,3))
