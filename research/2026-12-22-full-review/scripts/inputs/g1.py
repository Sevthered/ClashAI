from vlib import *
import pickle
v=V(7000,1); z=v.z; base=v.ev(); rng=np.random.default_rng(0); off=v.off
rid=np.repeat(np.arange(len(z['n'])),z['n']); gid=json.load(open('data/gen/xbow30_ft_ws80.json'))['card_vocab']
c2v={gid.index(c):vocab._ID[c.replace('-','_')] for c in('x-bow','tesla','knight','archers','skeletons','electro-spirit')}
# drop own unit of any play made <2.6 s ago (within 4 tiles of its spot)
drop=np.zeros(len(z['tok']),bool); t=z['tok']
for j in range(3):
    pa=z['past'][rid,j]; cv=np.array([c2v.get(int(c),-1) for c in pa[:,0]]); 
    drop|=(t[:,1]>0)&(t[:,0]==cv)&(pa[:,4]<2.6)&(pa[:,4]>=0)&(np.hypot((t[:,4]-pa[:,2])*18,(t[:,5]-pa[:,3])*32)<4)
def dr(a): a[drop,0]=-1; return a
has=np.array([drop[off[k]:off[k+1]].any() for k in v.idx]); print('rows with a just-played own unit',has.mean())
b=v.ev(dr); v.rep('own units of plays <2.6 s ago removed (as live), all',base,b); v.rep('  affected rows',base,b,has)
# enemy reader noise only: recall .65, wrong name .2
en=t[:,2]>0; miss=en&(rng.random(len(t))>=.65); wn=en&(rng.random(len(t))<.2)
from pipeline.live_noise import WRONG_NAMES
ks=[vocab.unit_id(k) for k in WRONG_NAMES]; w=np.array(list(WRONG_NAMES.values()),float); w/=w.sum(); alt=rng.choice(ks,len(t),p=w)
def f(a): a[wn,0]=alt[wn]; a[miss,0]=-1; return a
v.rep('enemy recall .65',base,v.ev(lambda a:(a.__setitem__((miss,0),-1),a)[1]))
v.rep('enemy wrong names .2',base,v.ev(lambda a:(a.__setitem__((wn,0),alt[wn]),a)[1]))
own=~en&(rng.random(len(t))>=.75)
v.rep('own recall .75',base,v.ev(lambda a:(a.__setitem__((own,0),-1),a)[1]))
