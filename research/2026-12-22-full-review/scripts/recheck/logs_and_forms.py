import json,sys,numpy as np
sys.path.insert(0,'research/2026-12-22-auto26-live'); import compare as c
M={r:[m for m in c.matches(r) if len(m)>20] for r in('auto24','auto26','auto27')}
# (a) own unit on the board after its accepted play
U={'knight':'knight','tesla':'tesla','x_bow':'x_bow','archers':'archer'}
for card,u in U.items():
    out=[]
    for lo,hi in((0,1),(1,2),(2,3),(3,4),(4,6)):
        n=k=0
        for ms in M.values():
            for m in ms:
                for i,r in enumerate(m):
                    q=r['decision']
                    if not(q['play'] and r.get('accepted') and q.get('card')==card): continue
                    x,y=q['x']*18,q['y']*32
                    for s in m[i+1:i+14]:
                        d=s['t_host']-r['t_host']
                        if lo<=d<hi: n+=1; k+=any(v[1]==0 and v[0].startswith(u) and np.hypot(v[2]-x,v[3]-y)<4 for v in s['reads']['units'])
        out.append(f'{lo}-{hi}s {k/max(n,1):.2f}')
    print('own',card,'read near its tap:',out)
# (e) Tesla / X-Bow landing offset
for card in('tesla','x_bow'):
    dx=[]
    for ms in M.values():
        for m in ms:
            for i,r in enumerate(m):
                q=r['decision']
                if q['play'] and r.get('accepted') and q.get('card')==card:
                    x,y=q['x']*18,q['y']*32
                    v=[a[2]-x for s in m[i+1:i+16] if 3<s['t_host']-r['t_host']<7 for a in s['reads']['units'] if a[1]==0 and a[0]==card and abs(a[2]-x)<2.5 and abs(a[3]-y)<2.5]
                    if v: dx.append((x,np.median(v)))
    d=np.array(dx); print(card,'n',len(d),'median dx',np.median(d[:,1]).round(2),'share 0.75-1.5 left',np.mean((d[:,1]<-.75)&(d[:,1]>-1.5)).round(2))
# (f) quiet board with X-Bow and 6+ elixir
p=[];pl=0
for ms in M.values():
    for m in ms:
        for r in m:
            R=r['reads']
            if 20<=R['t_sec']<120 and 'x_bow' in R['hand'] and (R['elixir'] or 0)>=6 and not any(u[1]==1 and u[3]>13 for u in R['units']): p.append(r['decision']['p_gate']); pl+=r['decision'].get('card')=='x_bow' and r['decision']['play']
p=np.array(p); print('quiet, X-Bow in hand, 6+ elixir: reads',len(p),'median gate',np.median(p).round(2),'p99',np.percentile(p,99).round(2),'>=0.65',(p>=.65).sum(),'X-Bows',pl)
# (d) barrel answers at a dead tower
n=k=0
for r_,ms in {**M,'auto25':[m for m in c.matches('auto25') if len(m)>20]}.items():
    for m in ms:
        for r in m:
            q=r['decision']
            if q['play'] and q.get('rule')=='barrel' and r.get('accepted'): n+=1; k+=r['tower_frac'][1 if q['barrel']=='L' else 2]<=0
print('barrel answers',n,'aimed at a tower already down',k)
f={}
for l in open('data/live_logs/battlelog.jsonl'):
    for cd in json.loads(l)['team'][0]['cards']: f.setdefault(cd['name'],set()).add((cd.get('evolutionLevel'),cd.get('maxEvolutionLevel')))
print('my forms (evolutionLevel, max):',f)
