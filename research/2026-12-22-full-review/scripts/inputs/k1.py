from dl import *
import collections
bb=pickle.load(open(R+'lbase.pkl','rb')); f=lambda b,k:tuple(a[k] for a in b)
ids=list(pol.deck.card_ids); fill=[];K=[]; agree=[];
prev=None
for i,x in enumerate(L):
    bs=x['bs']; h=list(bs.my_hand)
    if sum(c<0 for c in h)==1 and x['done'] and bs.t_sec-x['done'][-1][0]/20<2.6 and i>0:
        # state in which the last play was decided
        j=i-1
        while j>=0 and L[j]['m']==x['m'] and L[j]['tag']==x['tag'] and len(L[j]['done'])==len(x['done']): j-=1
        if j<0 or L[j]['m']!=x['m'] or L[j]['tag']!=x['tag']: continue
        miss=L[j]['bs'].my_next; P=ids[x['done'][-1][1]]
        if miss<0 or miss in h or miss==P: continue
        hh=[miss if c<0 else c for c in h]
        if len(set(hh))<4: continue
        q=[c for c in ids if c not in hh]; last={ids[d[1]]:n for n,d in enumerate(x['done'])}
        fresh=[c for c in q if c not in last]
        nx=bs.my_next if (bs.my_next>=0 and bs.my_next not in hh and bs.my_next!=P) else (fresh[0] if len(fresh)==1 else min(q,key=lambda c:last.get(c,-1)))
        K.append(i); fill.append(rep(bs,my_hand=tuple(hh),my_next=nx))
        for y in L[i+1:i+8]:
            if y['m']!=x['m'] or len(y['done'])!=len(x['done']): break
            if all(c>=0 for c in y['bs'].my_hand): agree.append(set(y['bs'].my_hand)==set(hh)); break
K=np.array(K); print('pad states filled',len(K),'fill agrees with the later full hand',np.mean(agree),len(agree))
aff=al.any(1); pl=(bb[0]>.65)&aff; print('model plays in these states',pl[K].sum(),'of',pl.sum())
r=run(pol,[torow(pol,b,L[i]['past']) for b,i in zip(fill,K)],al[K]); cmp('I blank slot filled',f(bb,K),r,al[K])
A=[pend(L[i])[0] for i in K]
r2=run(pol,[torow(pol,rep(b,units=a.units),L[i]['past']) for b,a,i in zip(fill,A,K)],al[K]); cmp('I+A (+ own unit)',f(bb,K),r2,al[K])
r3=run(pol,[torow(pol,rep(b,units=a.units,my_elixir=el(b).my_elixir),L[i]['past']) for b,a,i in zip(fill,A,K)],al[K]); cmp('I+A+elixir at landing',f(bb,K),r3,al[K])
# tau curve
for t in(.35,.5,.65,.75,.85): print('tau',t,'live play% per decision',round(100*(bb[0][aff]>t).mean(),1))
z=dict(np.load(R+'val_rows.npz')); g=json.load(open('data/gen/xbow30_ft_ws80.json'))['card_vocab']; k=(z['y_gate']==1)&(z['y_card']==g.index('tesla')); xt=z['y_xy'][k,0]*18
print('human Tesla x',collections.Counter(np.round(xt,1).tolist()).most_common(8),'n',k.sum())
