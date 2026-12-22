import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0]);sys.path.insert(0,'/Users/sebastian/ClashAI')
from fr import *; from lib import *; import numpy as np
from pathlib import Path
from pipeline.live.agent import *; from pipeline.live.perception import Perception; from pipeline.live.barrel import BarrelThreat,BarrelWatch
import os; os.chdir('/Users/sebastian/ClashAI')
C={"x_bow":6,"tesla":4,"knight":3,"archers":3,"fireball":4,"skeletons":1,"electro_spirit":1,"the_log":2}
p=Perception(XBOW30_BAB); pol=LivePolicy(Path('models/gen_sweep_d256x4_s0.pt'),tau=.65); pol.lead_s=LEAD_S
R=[r for m in load('auto27') for r in m['recs'] if r['decision']['play'] and 'the_log' in r['reads']['hand'] and not r['decision'].get('rule') and r['reads']['elixir'] and r['decision']['card']!='the_log' and 2<=r['reads']['elixir']<2+C[r['decision']['card']] and r.get('accepted')]
hit=0
for r in R[:12]:
    im=np.asarray(Image.open(near('a27',r['t_host'])).convert('RGB')); q=p.read(im)
    if q.t_sec is None or q.elixir is None: continue
    pol.new_match(); pol.prev_hand=list(q.hand)
    d=pol.decide(q,r['tower_frac'],[x is None or x>0 for x in r['tower_frac']],r['decision']['opp_elixir'],barrel=BarrelThreat('L',3.5,q.t_sec,cast_at=q.t_sec+0.5))
    if d['play']: hit+=1; print('L',r['_line'],'elixir',q.elixir,'Log in hand; barrel confirmed, Log due in 0.5 s; decide ->',d['card'],'leaves',q.elixir-C[d['card']],'rule',d.get('rule'))
print(hit,'of',len(R[:12]))
bw=BarrelWatch(launch_rule=True)
for t,x,y,s in [(0.0,336,148,.57),(.5,330,160,.59),(1.0,300,212,.62),(1.5,290,330,.71)]: th=bw.update_dets(t,[(np.array([x,y],float),s)])
print('barrel at a dead L tower ->',th)
