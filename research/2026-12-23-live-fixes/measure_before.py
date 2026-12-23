import sys,numpy as np,collections
sys.path.insert(0,'research/2026-12-22-full-review/scripts/live')
from lib import load
R=['auto23','auto24','auto25','auto26','auto27']
M=[m for r in R for m in load(r) if len(m['recs'])>20]
# Tesla landing by tapped x and y
rows=[]
for m in M:
    rs=m['recs']
    for i,r in enumerate(rs):
        q=r['decision']
        if q['play'] and r.get('accepted') and q.get('card')=='tesla':
            x,y=q['x']*18,q['y']*32
            v=[(a[2],a[3]) for s in rs[i+1:i+18] if 3<s['t_host']-r['t_host']<8 for a in s['reads']['units'] if a[1]==0 and a[0]=='tesla' and abs(a[2]-x)<2.5 and abs(a[3]-y)<2.5]
            if v: rows.append((x,y,*np.median(v,axis=0),r['cell_px'][0],r['cell_px'][1]))
rows=np.array(rows); print('tesla n',len(rows))
for ax,n in ((0,'x'),(1,'y')):
    print(n)
    for k in np.unique(rows[:,ax].round(2)):
        s=rows[abs(rows[:,ax]-k)<.02]; print('  tap',k,'px',set(s[:,4+ax].astype(int)),'n',len(s),'d',np.round(np.percentile(s[:,2+ax]-s[:,ax],[10,50,90]),2))
U={'knight':'knight','tesla':'tesla','x_bow':'x_bow','archers':'archer','skeletons':'skeleton','electro_spirit':'electro_spirit'}
for card,u in U.items():
    out=[]
    for lo in np.arange(0,7,.5):
        n=k=0
        for m in M:
            rs=m['recs']
            for i,r in enumerate(rs):
                q=r['decision']
                if not(q['play'] and r.get('accepted') and q.get('card')==card): continue
                for s in rs[i+1:i+18]:
                    d=s['t_host']-r['t_host']
                    if lo<=d<lo+.5: n+=1; k+=any(a[1]==0 and a[0]==u and np.hypot(a[2]-q['x']*18,a[3]-q['y']*32)<4 for a in s['reads']['units'])
        out.append('%.1f:%d%%'%(lo,100*k/max(n,1)))
    print(card,' '.join(out))
# unread elixir runs, blank next, blank hand
c=collections.Counter(); runs=[]
for m in M:
    run=0; T=m['recs'][-1]['t_host']
    for r in m['recs']:
        R_=r['reads']; c['n']+=1; e=R_['elixir'] is None; c['el none']+=e; c['next none']+=R_['next_card'] is None
        blanks=sum(h is None for h in R_['hand'])
        if e: run+=1; c['el none, blanks %d'%blanks]+=1; c['el none played']+=r['decision']['play']
        elif run: runs.append((run,round(T-r['t_host']))); run=0
    if run: runs.append((run,'END'))
print(c); print(collections.Counter(r for r,_ in runs), [x for x in runs if x[0]>1])
