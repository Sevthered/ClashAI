from lib import *
rng=np.random.default_rng(4); sc=Z['sc']; al=sc[:,64:70]>.5; pl=Z['y_gate']==1; vm=Z['split']==1; cards=np.array(V)[Z['y_card']]
spell=np.isin(cards,['fireball','the-log'])
one=pl&(al[:,4]!=al[:,5])&~spell; pocket=one&(Z['y_xy'][:,1]<15/32)
hs=(Z['y_xy'][:,0]<.5)==~al[:,4]
print('human non-spell pocket rows all splits',pocket.sum(),'on the dead side %.4f'%hs[pocket].mean(),'val',(pocket&vm).sum())
X=XY[:,0]*18;Y=XY[:,1]*32
def enc(m,b): 
    with torch.no_grad(): return m.encode_gen(b)['g']
for nm in sys.argv[1:]:
    m,_=load(nm)
    for lab,idx in (('val rows, human played pocket',np.where(pocket&vm)[0]),('val rows, one down',np.sort(rng.choice(np.where(one&vm)[0],1200,replace=False)))):
        b=rows.batch(idx); o=fwd(m,b); p=o['cell'].softmax(-1); dl=torch.as_tensor(~al[idx,4]); eh=Y<15; L=X<9
        same=torch.where(dl[:,None],L[None],~L[None]); r=(p*(same&eh)).sum(1); w=(p*(~same&eh)).sum(1); a=p.argmax(1); ae=eh[a]; asame=same[torch.arange(len(a)),a]
        print(nm,lab,'n',len(idx),'mass pocket right side %.3f, illegal side %.3f | argmax in enemy half %d, of them illegal side %d'%(r.mean(),w.mean(),ae.sum(),(ae&~asame).sum()))
    b=rows.batch(idx[:400]); s=b['sc'].clone()
    for o_ in (52,58,64): s[:,[o_+4,o_+5]]=s[:,[o_+5,o_+4]]
    g=enc(m,b); gs=enc(m,dict(b,sc=s)); s2=b['sc'].clone(); s2[:,52+4:52+6]=1;s2[:,64+4:64+6]=1; gu=enc(m,dict(b,sc=s2)); s3=b['sc'].clone(); s3[:,3]=(s3[:,3]+.2).clamp(max=1); ge=enc(m,dict(b,sc=s3))
    base=(g-g[torch.randperm(len(g))]).norm(dim=1).mean()
    print(nm,'global token shift relative to a random other row: swap L/R %.3f, tower back up %.3f, +2 elixir %.3f'%((g-gs).norm(dim=1).mean()/base,(g-gu).norm(dim=1).mean()/base,(g-ge).norm(dim=1).mean()/base))
