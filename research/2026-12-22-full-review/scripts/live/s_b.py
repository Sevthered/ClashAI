import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from sim import *
S=sys.argv[0].rsplit('/',1)[0]
import json
def h(n,t):
    from lib import load
    m=[m for m in load('auto27') if m['n']==n][0]; return min(m['recs'],key=lambda r:abs(r['reads']['t_sec']-t))['t_host']
t0=h(7,95)
def hide(t,im):
    if t0+12<=t<=t0+12+9.5:
        im=im.copy(); im[30:130,560:720]=0
    return im
for mm in (1,):
    print('B: timer hidden 9.5 s mid-match, --matches',mm)
    taps,_=run('a27',t0,t0+35,edit=hide,extra=(('matches',mm),),log=f'{S}/b{mm}.jsonl')
    R=[json.loads(l) for l in open(f'{S}/b{mm}.jsonl')]
    last=None
    for r in R:
        if 'event' in r: print('   ',r['event']);continue
        k=[None if x is None else round(x,2) for x in r['tower_frac']]
        if k!=last: print('   t %.1f'%r['reads']['t_sec'],'raw',r['reads']['tower_hp'],'frac',k,'opp_el',r['decision']['opp_elixir'])
        last=k
    os.remove(f'{S}/b{mm}.jsonl')
print('C: stream stalls at +10 s, 60 s more'); taps,_=run('a27',t0,t0+70,stale=t0+10); print('taps after stall',len([x for x in taps if x[0]>t0+11]),[x for x in taps if x[0]>t0+11][:8])
print('D: reader error'); run('a27',t0,t0+20,err_at=t0+5)
