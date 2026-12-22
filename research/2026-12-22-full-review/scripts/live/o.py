import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
from collections import Counter,defaultdict
# per run: seconds since last play while elixir==10; stall episodes; hand unread at high elixir
for run in RUNS:
    tot=Counter()
    for m in load(run):
        lastp=None
        for a,b in zip(m['recs'],m['recs'][1:]):
            dt=min(b['t_host']-a['t_host'],3); e=a['reads']['elixir']
            tot['s']+=dt
            if a['decision']['play']: lastp=a['t_host']
            if e is None: tot['noel']+=dt;continue
            if e==10: tot['ten']+=dt
            if e>=9 and lastp and a['t_host']-lastp>=8: tot['nine_8s']+=dt
            if e>=6 and all(h is None for h in a['reads']['hand']): tot['hand0']+=dt
            if e>=9 and sum(h is None for h in a['reads']['hand'])>=2: tot['hi_hand_unread']+=dt
    print(run,{k:round(v,1) for k,v in tot.items()})
