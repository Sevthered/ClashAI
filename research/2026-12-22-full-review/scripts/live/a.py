import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
from collections import Counter
tot=Counter()
for m in allm():
    R=m['recs']
    if not R: print(m['run'],m['n'],'EMPTY');continue
    t=[r['reads']['t_sec'] for r in R];h=[r['t_host'] for r in R]
    gaps=[(round(h[i+1]-h[i],1),round(t[i],0)) for i in range(len(h)-1) if h[i+1]-h[i]>3]
    jumps=[(round(t[i],1),round(t[i+1],1)) for i in range(len(h)-1) if abs((t[i+1]-t[i])-(h[i+1]-h[i]))>2.5]
    same=sum(R[i]['frame']==R[i+1]['frame'] for i in range(len(R)-1))
    pl=[r for r in R if r['decision']['play']]
    unc=[r for r in pl if r.get('accepted') is False]
    fb=[r for r in pl if 'foreground_block' in r]
    rules=Counter(r['decision'].get('rule') for r in R if r['decision'].get('rule'))
    ten=sum(r['reads']['elixir']==10 for r in R)
    noel=sum(r['reads']['elixir'] is None for r in R)
    txt=Counter((r['reads']['timer_text'] or '')[:1] for r in R)
    print(m['run'],m['n'],'line',m['line'],'n',len(R),'t %.0f-%.0f'%(t[0],t[-1]),'last',R[-1]['reads']['timer_text'],'gaps',gaps,'jumps',jumps,'same',same,'play',len(pl),'unc',len(unc),'fgblk',len(fb),'el10',ten,'noel',noel,dict(rules),'fr',[None if x is None else round(x,2) for x in R[-1]['tower_frac']])
    tot.update(play=len(pl),unc=len(unc),n=len(R))
print(tot)
