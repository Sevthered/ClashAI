from vlib import *
v=V(16000); base=v.ev(); z=v.z
import pickle; pickle.dump(base,open(R+'vbase16k.pkl','wb'))
print('reps',len(np.unique(z['rep'])),'rows',len(z['sc']))
en=z['tok'][:,2]>0; ch=z['tokb']!=z['tok'][:,0]; print('tokens renamed: enemy',(ch&en).sum()/en.sum(),'mine',(ch&~en).sum()/(~en).sum())
inv={v_:k for k,v_ in vocab._ID.items()}
import collections
print(collections.Counter(f"{inv[int(a)]}->{inv[int(b)]}" for a,b in zip(z['tok'][ch&en,0],z['tokb'][ch&en])).most_common(20))
has=np.array([ (ch[v.off[k]:v.off[k+1]]).any() for k in v.idx]); print('rows with a renamed unit',has.mean())
def names(t): t[:,0]=z['tokb']; return t
v.rep('live body names, all rows',base,v.ev(names)); b=v.ev(names); v.rep('live body names, rows with such a body',base,b,has)
def hp1(t): t[:,6]=1; return t
hh=np.array([ (z['tok'][v.off[k]:v.off[k+1],6]<.999).any() for k in v.idx])
b=v.ev(hp1); v.rep('hp=1',base,b); v.rep('hp=1, rows with damage',base,b,hh)
def elf(s): e=s[:,3]*10; s[:,3]=np.where(e>=9.999,1.0,(np.floor(e)+.5)/10); return s
v.rep('my elixir floor+.5',base,v.ev(scf=elf))
def opp(s): s[:,5]=np.minimum(1,s[:,5]+.15*(s[:,0]*300>120)); return s
v.rep('opp elixir +1.5 after 120s',base,v.ev(scf=opp))
