from dl import *
bb=pickle.load(open(R+'lbase.pkl','rb')); m,r=pickle.load(open(R+'A.pkl','rb')) if False else (None,None)
f=lambda b,k:tuple(a[k] for a in b)
P=[pend(x,2.6) for x in L]; m=np.array([a for _,a in P]); tg=np.array([x['tag'] for x in L]); g=np.array([not x['rec']['decision'].get('rule') and x['rec']['decision']['play'] for x in L]); K=np.where(m)[0]
r=run(pol,[torow(pol,P[i][0],L[i]['past']) for i in K],al[K])
for tag in('auto26','auto27'):
    k=tg[K]==tag; cmp(f'A {tag} affected (<2.6 s)',f(bb,K[k]),f(r,k),al[K[k]])
    real=g&(tg==tag); lost=sum(1 for n,i in enumerate(K) if real[i] and r[0][n]<=.65); print('  real model-gate plays',real.sum(),'cancelled when the own unit is shown',lost, round(lost/real.sum(),3))
    e=[L[i]['rec']['reads']['elixir'] or 0 for n,i in enumerate(K) if real[i] and r[0][n]<=.65]; print('  elixir at those plays',np.mean(e).round(2))
