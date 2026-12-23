import sys,numpy as np,collections
sys.path.insert(0,'research/2026-12-22-full-review/scripts/live'); import lib
def rep(run):
    M=[m for m in lib.load(run) if len(m['recs'])>20]; T=[]; C=collections.Counter(); gaps=[]; el=[]
    for m in M:
        rs=m['recs']; last=None
        for i,r in enumerate(rs):
            q=r['decision']; C['reads']+=1; C['elixir10']+=r['reads']['elixir']==10
            if not q['play']: continue
            C['plays']+=1; C['unconfirmed']+=not r.get('accepted'); C['el none play']+=r['reads']['elixir'] is None
            if not q.get('rule') and r['reads']['elixir'] is not None: el.append(r['reads']['elixir'])
            if last is not None: C['play within 2.6 s of last']+=r['t_host']-last<2.6
            last=r['t_host']
            if q.get('card')=='tesla' and r.get('accepted'):
                v=[(a[2]-q['x']*18,a[3]-q['y']*32) for s in rs[i+1:i+18] if 3.2<s['t_host']-r['t_host']<8 for a in s['reads']['units'] if a[1]==0 and a[0]=='tesla' and abs(a[2]-q['x']*18)<2.5 and abs(a[3]-q['y']*32)<2.5]
                T.append((round(q['x']*18,1),round(q['y']*32,1),*(np.median(v,0).round(2) if v else (None,None))))
    n=C['reads']; print(run,'matches',len(M),dict(C),'plays/min %.1f'%(C['plays']/(sum(m['recs'][-1]['t_host']-m['recs'][0]['t_host'] for m in M)/60)),'mean elixir at model play %.2f'%np.mean(el))
    return T
for r in ('auto26','auto27'): rep(r)
print('tesla (x, y, dx, dy):',rep('auto28'))
