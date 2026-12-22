from lib import *
COST={'archers':3,'electro-spirit':1,'fireball':4,'knight':3,'skeletons':1,'tesla':4,'the-log':2,'x-bow':6}
rng=np.random.default_rng(2)
iv=np.sort(rng.choice(val,1500,replace=False)); b=rows.batch(iv); y=b['gate'].numpy()
el=b['sc'][:,3].numpy()*10; hand=np.array(V)[b['hand_card'].numpy()]; hc=np.array([[COST.get(c,99) for c in r] for r in hand])
def setel(b,e): sc=b['sc'].clone(); sc[:,3]=e/10; return dict(b,sc=sc)
for nm in sys.argv[1:]:
    m,_=load(nm); o=fwd(m,b); p=torch.sigmoid(o['gate']).numpy()
    print('==',nm,'n',len(y),'play share',y.mean())
    # calibration in the sampled mix
    print('CALIB bins:',' '.join('%.1f-%.1f:%.2f/%.2f(%d)'%(l,l+.1,p[k].mean(),y[k].mean(),k.sum()) for l in np.arange(0,1,.1) for k in [(p>=l)&(p<l+.1)] if k.any()), 'ECE %.3f'%sum(k.mean()*abs(p[k].mean()-y[k].mean()) for l in np.arange(0,1,.1) for k in [(p>=l)&(p<l+.1)] if k.any()))
    print('BY ELIXIR model p / human play share / share p>.65:',' '.join('%d:%.2f/%.2f/%.2f(%d)'%(e,p[k].mean(),y[k].mean(),(p[k]>.65).mean(),k.sum()) for e in range(11) for k in [el.astype(int)==e] if k.any()))
    G=np.stack([torch.sigmoid(fwd(m,setel(b,e+.5 if e<10 else 10.))['gate']).numpy() for e in range(11)],1)
    print('SWEEP mean p by elixir',np.round(G.mean(0),3),'share>.65',np.round((G>.65).mean(0),3))
    dr=np.diff(G,axis=1); print(' rows with any drop >.05 going up 1 elixir %.3f; drop>.15 %.3f; p(10)<p(5) %.3f'%((dr<-.05).any(1).mean(),(dr<-.15).any(1).mean(),(G[:,10]<G[:,5]).mean()))
    # nothing affordable at elixir 0
    aff=np.stack([(hc<=e).any(1) for e in range(11)],1); print(' p>.65 with NOTHING affordable: %.4f of %d (row,elixir) pairs'%(((G>.65)&~aff).sum()/(~aff).sum(),(~aff).sum()))
    # top card affordability, at gate-open rows, real elixir
    for e in (1,2,3,4,5):
        oo=fwd(m,setel(b,e+.5)); top=oo['card'].argmax(1).numpy(); c=hc[np.arange(len(top)),top]; k=(torch.sigmoid(oo['gate']).numpy()>.65)
        print('  elixir %d: gate open n %d, model top card costs more than elixir %.3f'%(e,k.sum(),(c[k]>e).mean() if k.any() else np.nan))
    # opp elixir sensitivity, unit hp=1, conf
    def tokset(**kw):
        t=b['tok'].clone()
        if 'hp' in kw: t[...,6]=torch.where(b['mask'],torch.ones_like(t[...,6]),t[...,6])
        return dict(b,tok=t)
    q=torch.sigmoid(fwd(m,tokset(hp=1))['gate']).numpy(); print('HP=1 (what live feeds): mean dp %+.4f mean|dp| %.4f flips@.65 %.4f'%((q-p).mean(),abs(q-p).mean(),((q>.65)!=(p>.65)).mean()))
