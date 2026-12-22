import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
for m in allm():
    for i,r in enumerate(m['recs']):
        d=r['decision']
        if d.get('rule')=='barrel':
            nx=m['recs'][i+1:i+6]
            print(m['run'],m['n'],'L',r['_line'],'t %.1f'%r['reads']['t_sec'],d.get('card'),'tower',d.get('barrel'),'frac',r['tower_frac'][1 if d.get('barrel')=='L' else 2],'el',r['reads']['elixir'],'acc',r.get('accepted'),'hand',r['reads']['hand'],'opp has gb','goblin_barrel' in r['opp_cycle']['deck'])
