from lib import *
# decode: argmax half-cell vs best tile (non-Tesla), paired; X-Bow own-half lane counterfactual sensitivity; missing-unit robustness
rng=np.random.default_rng(6); pl=val[Z['y_gate'][val]==1]; cards=np.array(V)
idx=np.sort(rng.choice(pl[Z['y_card'][pl]!=V.index('tesla')],5000,replace=False)); b=rows.batch(idx)
for nm in sys.argv[1:]:
    m,_=load(nm); o=fwd(m,b); T=tilemass(o['cell']).flatten(1); a=tile_of_cell(o['cell'].argmax(1)); t=T.argmax(1); lab=tile_of_cell(cell_label(b['xy'],'floor'))
    A=(a==lab).numpy();B=(t==lab).numpy(); dx=lambda q:np.hypot((q%18-lab%18).numpy(),(q//18-lab//18).numpy())
    print(nm,'n',len(idx),'tile acc argmax-cell %.4f best-tile %.4f; differ %.3f; only-B %d only-A %d z %.2f; mean dist %.2f -> %.2f'%(A.mean(),B.mean(),(a!=t).float().mean(),(B&~A).sum(),(A&~B).sum(),((B&~A).sum()-(A&~B).sum())/max(1,((B^A).sum())**.5),dx(a).mean(),dx(t).mean()))
