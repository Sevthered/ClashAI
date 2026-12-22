import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
from collections import Counter
TR={"knight","archers","skeletons","electro_spirit","tesla","x_bow"}
c=Counter()
for m in allm():
    for r in m['recs']:
        d=r['decision']
        if not d['play'] or 'accepted' not in r: continue
        x,y=d['x']*18,d['y']*32
        c['plays']+=1
        if r['reads']['elixir'] is None: c['no elixir']+=1; continue
        f=r['tower_frac']
        lane=4 if x<9 else 5
        if d['card'] in TR and y<17:
            c['enemy side']+=1
            print('ENEMY SIDE',m['run'],m['n'],'L',r['_line'],'t %.0f'%r['reads']['t_sec'],d['card'],'xy %.1f %.1f'%(x,y),'enemy lane frac',f[lane],'acc',r['accepted'])
        # own tower footprints
        if d['card'] in TR|{"the_log"}:
            for i,(tx,ty,h) in enumerate([(9,29,2),(3.5,25.5,1.5),(14.5,25.5,1.5)]):
                if abs(x-tx)<h and abs(y-ty)<h and d['card']!='the_log' and (i==0 or (f[i] or 1)>0):
                    c['on tower']+=1; print('ON TOWER',m['run'],m['n'],'L',r['_line'],d['card'],'xy %.1f %.1f'%(x,y),'acc',r['accepted'],d.get('rule'))
        if d['card']=='the_log' and y<17: c['log enemy side']+=1; print('LOG',m['run'],m['n'],r['_line'],y,r['accepted'])
        if not(0.4<x<17.6) or not (0.4<y<31.6): print('EDGE',m['run'],m['n'],r['_line'],d['card'],x,y,r['accepted'])
print(c)
