from lib import *
rng=np.random.default_rng(1)
pl=val[Z['y_gate'][val]==1]; ip=np.sort(rng.choice(pl,4000,replace=False)); b=rows.batch(ip)
card=np.array(V)[b['card'].numpy()]
x=b['xy'][:,0].numpy()*18
print('human centre columns: x=8.5 %.3f x=9.5 %.3f x=9 %.3f'%((abs(x-8.5)<.1).mean(),(abs(x-9.5)<.1).mean(),(abs(x-9)<.1).mean()))
for nm in sys.argv[1:]:
    m,_=load(nm); o=fwd(m,b); om=fwd(m,mirror(b))
    T=tilemass(o['cell']); Tm=tilemass(om['cell']).flip(-1)
    lm=lambda t:t[:,:,:8].sum((1,2)).numpy(); rm=lambda t:t[:,:,10:].sum((1,2)).numpy()
    tv=(.5*(T-Tm).abs().sum((1,2))).numpy()
    a=T.flatten(1).argmax(1).numpy(); am=Tm.flatten(1).argmax(1).numpy()
    ax,ay,mx,my=a%18,a//18,am%18,am//18
    print('==',nm)
    for c in ['ALL-but-tesla']+sorted(set(card)):
        k=(card!='tesla') if c.startswith('ALL') else card==c
        wide=k&((ax<7)|(ax>10))   # clear lane choice
        print('%-16s n %4d TV %.3f | left/right mass orig %.3f/%.3f mirrored-back %.3f/%.3f human %.3f/%.3f | argmax tile same %.3f, >1.5 tiles %.3f | clear-lane rows n %d, lane flips %.3f'%(c,k.sum(),tv[k].mean(),lm(T)[k].mean(),rm(T)[k].mean(),lm(Tm)[k].mean(),rm(Tm)[k].mean(),(x[k]<8).mean(),(x[k]>10).mean(),(a[k]==am[k]).mean(),(np.hypot(ax-mx,ay-my)[k]>1.5).mean(),wide.sum(),((ax<9)!=(mx<9))[wide].mean()))
