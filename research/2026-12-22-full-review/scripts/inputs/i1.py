from dl import *
import collections
bb=pickle.load(open(R+'lbase.pkl','rb')); f=lambda b,k:tuple(a[k] for a in b)
pad=np.array([sum(c<0 for c in x['bs'].my_hand) for x in L]); npad=np.array([x['bs'].my_next<0 for x in L])
gap=np.array([x['bs'].t_sec-x['done'][-1][0]/20 if x['done'] else 999 for x in L])
print('pads per state',np.bincount(pad),'next pad',npad.mean())
for a,b in((0,1),(1,1.5),(1.5,2),(2,2.5),(2.5,3),(3,99),(100,1e9)): k=(gap>=a)&(gap<b); print(f'  gap {a}-{b}: n {k.sum()} pad share {(pad[k]>0).mean():.2f}')
new=[];ok=[]
for i,x in enumerate(L):
    o=None
    if pad[i]:
        for j in range(i+1,min(i+14,len(L))):
            y=L[j]
            if y['m']!=x['m'] or y['tag']!=x['tag'] or len(y['done'])!=len(x['done']): break
            if pad[j]==0 and y['bs'].my_next>=0 and all(a<0 or a in y['bs'].my_hand for a in x['bs'].my_hand): o=y; break
    ok.append(o is not None); new.append(rep(x['bs'],my_hand=o['bs'].my_hand,my_next=o['bs'].my_next) if o else None)
ok=np.array(ok); print('pad states with a known full hand later',ok.sum(),'of',(pad>0).sum())
K=np.where(ok)[0]; r=run(pol,[torow(pol,new[i],L[i]['past']) for i in K],al[K]); cmp('I blank slot filled with the card that arrives',f(bb,K),r,al[K])
aff=al.any(1); pl=(bb[0]>.65)&aff; print('share of model plays in these states',pl[K].sum()/pl.sum())
# also + own pending unit
r2=run(pol,[torow(pol,rep(new[i],units=pend(L[i])[0].units),L[i]['past']) for i in K],al[K]); cmp('I+A',f(bb,K),r2,al[K])
# wrong next/hand
print('next equals a hand card',np.mean([x['bs'].my_next in x['bs'].my_hand for x in L if x['bs'].my_next>=0]),'dup',np.mean([len(set(h:=[c for c in x['bs'].my_hand if c>=0]))<len(h) for x in L]))
print('elixir unread',np.mean([x['rec']['reads']['elixir'] is None for x in L]))
# el at start w/o plays
z=dict(np.load(R+'val_rows.npz')); t=z['sc'][:,0]*300; n=z['past'][:,0,0]==0
for a in range(0,14,2):
    k=n&(t>=a)&(t<a+2); q=[x['bs'].my_elixir for x in L if not x['done'] and a<=x['bs'].t_sec<a+2 and x['rec']['reads']['elixir'] is not None]
    print('t',a,'train el',round(float(z['sc'][k,3].mean()*10),2),k.sum(),'live (floor+.5)',round(float(np.mean(q)),2) if q else None,len(q),end=' | ')
print()
# retries: el - cost
g=json.load(open('data/gen/xbow30_ft_ws80.json'))['card_vocab']; cost={'x-bow':6,'tesla':4,'knight':3,'archers':3,'fireball':4,'skeletons':1,'electro-spirit':1,'the-log':2}
pr=z['y_gate']==1; d=z['sc'][pr,3]*10-np.array([cost[g[c]] for c in z['y_card'][pr]]); print('play rows: el-cost <0.04',(d<.04).mean(),'<0.2',(d<.2).mean(),'<0',(d<-1e-3).mean())
for c in cost: k=np.array([g[q]==c for q in z['y_card'][pr]]); print(c,round((d[k]<.04).mean(),3),end=' ')
# geometry of my buildings
print()
for c in('x_bow','tesla','knight','archers'):
    D=[]
    for x in L:
        for tk,s,px,py in x['done'][-3:]:
            dt=x['bs'].t_sec-tk/20
            if CN[s]==c and (3.5 if c in('x_bow','tesla') else 2.4)<=dt<(8 if c in('x_bow','tesla') else 2.9):
                q=[u for u in x['bs'].units if u.side==0 and u.cls==ID_[c]] if False else [u for u in x['bs'].units if u.side==0 and u.cls==vocab._ID[c]]
                if q:
                    u=min(q,key=lambda u:np.hypot((u.x-px)*18,(u.y-py)*32)); D.append(((u.x-px)*18,(u.y-py)*32))
    D=np.array(D); print(c,'detected - tapped tiles: median',np.median(D,0).round(2),'p10',np.quantile(D,.1,0).round(2),'p90',np.quantile(D,.9,0).round(2),'>1.5t',(np.hypot(*D.T)>1.5).mean().round(3),'n',len(D))
# enemy positions in water / tower tiles after lead
bad=wat=n_=0
from pipeline.live.perception import TOWER_TILES
fly=pol.flying
for x in L:
    alv=[tw.alive for tw in x['bs'].towers]
    for u in x['rec']['reads']['units']:
        if u[1]!=1 or fly.get(u[0]): continue
        n_+=1; X,Y=u[2],u[3]
        if 15<=Y<17 and int(X) not in(2,3,4,13,14,15): wat+=1
        for (x0,y0,x1,y1),a in zip(TOWER_TILES,alv):
            if a and x0<=int(X)<=x1 and 31-y1<=int(Y)<=31-y0: bad+=1
print('led ground enemies in water',wat/n_,'inside a standing tower',bad/n_,n_)
en=z['tok'][z['tok'][:,2]>0]; inv={v:k for k,v in vocab._ID.items()}; X,Y=en[:,4]*18,en[:,5]*32
fl=np.array([fly.get(inv[int(c)],fly.get(inv[int(c)][:-1],False)) for c in en[:,0]]); w=(~fl)&(Y>=15)&(Y<17)&~np.isin(X.astype(int),[2,3,4,13,14,15]); print('train same water',w.sum()/(~fl).sum())
print('dropped None-key enemy',collections.Counter(u[0] for x in L for u in x['rec']['reads']['units'] if KEY.get(u[0]) is None))
