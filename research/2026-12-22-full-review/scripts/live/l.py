import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
from collections import Counter
for m in allm():
    R=m['recs']; i=0
    while i<len(R):
        if (R[i]['reads']['elixir'] or 0)>=9:
            j=i
            while j<len(R) and (R[j]['reads']['elixir'] or 0)>=9: j+=1
            if R[j-1]['t_host']-R[i]['t_host']>=4:
                seg=R[i:j]
                print(m['run'],m['n'],'L',R[i]['_line'],'t %.0f-%.0f'%(R[i]['reads']['t_sec'],R[j-1]['reads']['t_sec']),'el10',sum(r['reads']['elixir']==10 for r in seg),dict(Counter(r['decision']['why'] for r in seg)),'p max %.2f'%max(r['decision']['p_gate'] for r in seg),'rule',Counter(r['decision'].get('rule') for r in seg if r['decision'].get('rule')),'opp_el',seg[-1]['decision']['opp_elixir'],'hand',seg[len(seg)//2]['reads']['hand'],'units',[(u[0],u[1]) for u in seg[len(seg)//2]['reads']['units']][:6],'fr',[None if x is None else round(x,1) for x in seg[0]['tower_frac']])
            i=j
        else: i+=1
