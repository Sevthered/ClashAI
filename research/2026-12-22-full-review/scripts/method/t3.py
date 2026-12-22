from lib import *
rng=np.random.default_rng(3)
XB=V.index('x-bow'); sc=Z['sc']; al=sc[:,64:70]>.5; pl=Z['y_gate']==1; vm=Z['split']==1
cards=np.array(V)[Z['y_card']]
def swap(b):
    s=b['sc'].clone()
    for o in (52,58,64): s[:,[o+4,o+5]]=s[:,[o+5,o+4]]
    return dict(b,sc=s)
def kill(b,left):   # enemy princess down on given side
    s=b['sc'].clone(); j=4 if left else 5
    s[:,52+j]=0; s[:,64+j]=0; return dict(b,sc=s)
def regions(cell,dead_left):   # masses: dead lane own half, live lane own half, pocket (dead side enemy half), illegal other
    p=cell.softmax(-1); X=XY[:,0]*18; Y=XY[:,1]*32; own=Y>=17; riv=(Y>=15)&(Y<17); L=X<9
    dl=torch.as_tensor(dead_left)
    f=lambda k:(p*k).sum(1)
    same=torch.where(dl[:,None],L[None],~L[None])
    return [f(same&(Y>=15)),f(~same&(Y>=15)),f(same&(Y<15)),f(~same&(Y<15))]
for nm in sys.argv[1:]:
    m,_=load(nm); print('==',nm)
    one=np.where(pl&vm&(al[:,4]!=al[:,5]))[0]; one=np.sort(rng.choice(one,min(1500,len(one)),replace=False))
    b=rows.batch(one); o=fwd(m,b); s=fwd(m,swap(b)); dl=~al[one,4]
    # NOTE after swap the dead side is the other one; report by TRUE fallen side of each input
    c=cards[one]; xy=Z['y_xy'][one]; own=xy[:,1]>=15/32; same=(xy[:,0]<.5)==dl
    for grp,k in (('building/siege x-bow',c=='x-bow'),('tesla',c=='tesla'),('troops',np.isin(c,['knight','archers','skeletons','electro-spirit'])),('spells',np.isin(c,['fireball','the-log']))):
        if not k.any(): continue
        a=[float(v[k].mean()) for v in regions(o['cell'],dl)]; t=[float(v[k].mean()) for v in regions(s['cell'],~dl)]
        h=[(same&own)[k].mean(),(~same&own)[k].mean(),(same&~own)[k].mean(),(~same&~own)[k].mean()]
        tv=(.5*(o['cell'].softmax(-1)-s['cell'].softmax(-1)).abs().sum(1))[torch.as_tensor(k)].mean()
        print(' one down %-22s n %4d human d/l/pocket/oth %s | model %s | flags swapped %s | TV %.3f'%(grp,k.sum(),np.round(h,2),np.round(a,2),np.round(t,2),tv))
    print(' gate dp swap %.4f'%((torch.sigmoid(o['gate'])-torch.sigmoid(s['gate'])).abs().mean()))
    two=np.where(pl&vm&al[:,4]&al[:,5])[0]; two=np.sort(rng.choice(two,2000,replace=False)); b=rows.batch(two); o=fwd(m,b); c=cards[two]
    # legality with both towers standing: non-spell mass in enemy half
    p=o['cell'].softmax(-1); Y=XY[:,1]*32; ill=(p*(Y<15)).sum(1).numpy(); am=(Y[o['cell'].argmax(1)]<15).numpy(); hum=Z['y_xy'][two][:,1]*32<15
    ns=~np.isin(c,['fireball','the-log','goblin-barrel','miner'])
    print(' LEGAL both up, non-spell n %d: mass in enemy half %.4f, argmax there %.4f, human there %.4f'%(ns.sum(),ill[ns].mean(),am[ns].mean(),hum[ns].mean()))
    # river + own tower footprints
    X=XY[:,0]*18; riv=(Y>=15)&(Y<17)&~(((X>=2)&(X<5))|((X>=13)&(X<16))); 
    kf=((X>=7)&(X<11)&(Y>=27)&(Y<31)); pf=(((X>=2)&(X<5))|((X>=13)&(X<16)))&(Y>=24)&(Y<27)
    for nme,r in (('river',riv),('my king tiles',kf),('my princess tiles (standing)',pf)):
        print('   %-30s argmax %.4f mass %.4f'%(nme,r[o['cell'].argmax(1)][torch.as_tensor(ns)].float().mean(),(p*r).sum(1)[torch.as_tensor(ns)].mean()))
    # kill one lane counterfactual
    for left in (True,False):
        k2=fwd(m,kill(b,left)); dl=np.full(len(two),left); k=c=='x-bow'; kt=np.isin(c,['knight','archers','skeletons','electro-spirit'])
        for g,kk in (('x-bow',k),('troops',kt)):
            a=[float(v[kk].mean()) for v in regions(o['cell'],dl)]; t=[float(v[kk].mean()) for v in regions(k2['cell'],dl)]
            print(' KILL %s %-6s n %d: before %s after %s'%('L' if left else 'R',g,kk.sum(),np.round(a,3),np.round(t,3)))
