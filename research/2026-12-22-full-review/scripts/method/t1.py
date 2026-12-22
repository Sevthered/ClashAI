from lib import *
rng=np.random.default_rng(0)
pl=val[Z['y_gate'][val]==1]; wa=val[Z['y_gate'][val]==0]
ip=np.sort(rng.choice(pl,2500,replace=False)); iw=np.sort(rng.choice(wa,2500,replace=False))
for nm in sys.argv[1:]:
    m,st=load(nm); print('==',nm,'epoch',st.get('epoch'),'grid',st['args']['grid'])
    b=rows.batch(ip); o=fwd(m,b); om=fwd(m,mirror(b))
    bw=rows.batch(iw); ow=fwd(m,bw); owm=fwd(m,mirror(bw))
    # 1 mirror
    g=torch.sigmoid(torch.cat([o['gate'],ow['gate']])); gm=torch.sigmoid(torch.cat([om['gate'],owm['gate']]))
    print('MIRROR n',len(g),'mean|dp| %.4f p95 %.3f'%((g-gm).abs().mean(),(g-gm).abs().quantile(.95)),'gate flips@.65 %.4f'%(((g>.65)!=(gm>.65)).float().mean()))
    print(' card top1 changes %.4f'%((o['card'].argmax(1)!=om['card'].argmax(1)).float().mean()))
    T=tilemass(o['cell']); Tm=tilemass(om['cell']).flip(-1)
    a=o['cell'].argmax(1); am=om['cell'].argmax(1)
    ax,ay=XY[a,0]*18,XY[a,1]*32; mx,my=18-XY[am,0]*18,XY[am,1]*32
    d=torch.sqrt((ax-mx)**2+(ay-my)**2)
    print(' cell: argmax moved >1.5 tiles %.4f, lane side differs %.4f, TV of tile dist %.3f, median move %.2f'%((d>1.5).float().mean(),((ax<9)!=(mx<9)).float().mean(),(.5*(T-Tm).abs().sum((1,2))).mean(),d.median()))
    left=lambda t:t[:,:,:9].sum((1,2)); L=left(T).mean();Lm=left(Tm).mean(); print(' mean left mass orig %.3f mirrored-back %.3f; human left %.3f'%(L,Lm,(b['xy'][:,0]<.5).float().mean()))
    # argmax half-cell vs argmax tile
    tt=T.flatten(1).argmax(1); ta=tile_of_cell(a); lab=tile_of_cell(cell_label(b['xy'],'lattice')); labf=tile_of_cell(cell_label(b['xy'],'floor'))
    print('DECODE argmax-cell tile != argmax tile %.4f; tile acc by argmax cell %.4f, by tile mass %.4f; label tile floor!=lattice %.4f'%((tt!=ta).float().mean(),(ta==labf).float().mean(),(tt==labf).float().mean(),(lab!=labf).float().mean()))
    ens=(T+Tm)/2; print(' mirror-averaged tile acc %.4f'%((ens.flatten(1).argmax(1)==labf).float().mean()), 'tile nll %.3f -> %.3f'%(-(T.flatten(1).gather(1,labf[:,None]).log().mean()),-(ens.flatten(1).gather(1,labf[:,None]).log().mean())))
    # calibration on val mix (true mix)
    y=torch.cat([torch.ones(len(ip)),torch.zeros(len(iw))])
