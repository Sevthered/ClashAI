from vlib import *
z=dict(np.load(R+'val_rows.npz')); off=np.r_[0,np.cumsum(z['n'])]
L=pickle.load(open(R+'live.pkl','rb')); rows=pickle.load(open(R+'rows.pkl','rb'))
gid=json.load(open('data/gen/xbow30_ft_ws80.json'))['card_vocab']; 
CARDS=['x-bow','tesla','knight','archers','skeletons','electro-spirit']
cid={c:gid.index(c) for c in CARDS}; vid={c:vocab._ID[c.replace('-','_')] for c in CARDS}
bins=[0,.5,1,1.5,2,2.5,3,4,6,10,15,20,25,30]
def table(get,N,name):
    print(name)
    for c in CARDS:
        num=np.zeros(len(bins)-1);den=np.zeros(len(bins)-1);cnt=np.zeros(len(bins)-1)
        for i in range(N):
            past,tok=get(i); k=[j for j in range(3) if past[j,0]==cid[c]]
            if not k: continue
            dt=past[k[0],4]; b=np.searchsorted(bins,dt,'right')-1
            if b>=len(bins)-1: continue
            me=tok[(tok[:,1]>0)&(tok[:,0]==vid[c])]
            if len(me) and c in('x-bow','tesla'): me=me[np.hypot((me[:,4]-past[k[0],2])*18,(me[:,5]-past[k[0],3])*32)<2]
            den[b]+=1; num[b]+=len(me)>0; cnt[b]+=len(me)
        print(f"  {c:15s}",' '.join(f"{100*a/max(d,1):4.0f}({n/max(a,1):.1f})" for a,d,n in zip(num,den,cnt)),' n',den.astype(int).tolist())
print('bins',bins)
table(lambda i:(z['past'][i],z['tok'][off[i]:off[i+1]]),len(z['sc']),'TRAIN: % rows with my unit of the last-played card present (mean count)')
table(lambda i:(rows[i]['past'],rows[i]['tok'][rows[i]['mask']]),len(rows),'LIVE')
