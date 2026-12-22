from vlib import *
import collections
L=pickle.load(open(R+'live.pkl','rb'))
seen=collections.Counter(); miss=collections.Counter()
for a,b,c in zip(L,L[1:],L[2:]):
    if not(a['m']==b['m']==c['m'] and a['tag']==c['tag'] and c['bs'].t_sec-a['bs'].t_sec<=1.3): continue
    for u in a['rec']['reads']['units']:
        near=lambda S:[v for v in S['rec']['reads']['units'] if v[0]==u[0] and v[1]==u[1] and np.hypot(v[2]-u[2],v[3]-u[3])<=2.5]
        if near(c): k=('mine' if u[1]==0 else 'enemy (led positions)',u[0] if u[1]==0 else ''); seen[k]+=1; miss[k]+=not near(b)
print('flicker: seen at i-1 and i+1, missing at i:',{k:(round(miss[k]/seen[k],3),seen[k]) for k in seen})
v=V(7000,1); z=v.z; base=v.ev(); t=z['tok']; off=v.off
gd=P.game_data()['units']; fly={}
for u,i in gd.items():
    if KEY.get(u): fly[vocab._ID[KEY[u]]]=bool(i.get('flying')) and not i.get('building')
fl=np.array([fly.get(int(c),False) for c in z['tokb']]); X=t[:,4]*18;Y=t[:,5]*32; kill=np.zeros(len(t),bool)
for k in v.idx:
    a,b=off[k],off[k+1]; 
    if b-a<2: continue
    kept=[]
    for i in range(a,b):
        if any(t[j,1]==t[i,1] and fl[j]==fl[i] and np.hypot(X[i]-X[j],Y[i]-Y[j])<.6 for j in kept): kill[i]=True
        else: kept.append(i)
sel=np.zeros(len(t),bool)
for k in v.idx: sel[off[k]:off[k+1]]=True
en=t[:,2]>0; print('tokens the 0.6-tile merge removes: enemy',kill[sel&en].mean(),'mine',kill[sel&~en].mean()); has=np.array([kill[off[k]:off[k+1]].any() for k in v.idx]); print('rows',has.mean())
b=v.ev(lambda a:(a.__setitem__((kill,0),-1),a)[1]); v.rep('0.6 tile merge of same-side bodies',base,b); v.rep('  affected',base,b,has)
for tau in(.5,.65,.8): 
    g=z['y_gate'][v.idx]; p=base['p']; k=(p>tau-.05)&(p<tau+.05); print('calibration near',tau,'n',k.sum(),'true play share',g[k].mean())
