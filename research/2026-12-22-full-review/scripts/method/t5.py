from lib import *
# situation table: human vs model, all val play rows of the X-Bow deck (sampled), + argmax-cell vs lattice decode
rng=np.random.default_rng(5); sc=Z['sc']; al=sc[:,64:70]>.5; vm=Z['split']==1; pl=Z['y_gate']==1
idx=np.sort(rng.choice(np.where(vm)[0],4000,replace=False)); b=rows.batch(idx); y=Z['y_gate'][idx]; cards=np.array(V)
tok=b['tok'].numpy(); mask=b['mask'].numpy(); en=(tok[...,2]>.5)&mask; ey=tok[...,5]*32
t=Z['tick'][idx]/20; el=sc[idx,3]*10; A=al[idx]
near=(en&(ey>=17)).sum(1); far=(en&(ey<15)).sum(1)
S={'opening <10s':t<10,'no enemy on board':en.sum(1)==0,'enemy in my half 1-2':(near>0)&(near<=2),'enemy in my half 3+':near>=3,'elixir 9.5+':el>=9.5,'elixir <3':el<3,'my princess down':~A[:,1]|~A[:,2],'enemy princess down':(~A[:,4]|~A[:,5]),'overtime':t>=180,'my princess <25% hp':((sc[idx,53]<.25)&A[:,1])|((sc[idx,54]<.25)&A[:,2])}
hand=cards[b['hand_card'].numpy()]; hasx=(hand=='x-bow').any(1)
for nm in sys.argv[1:]:
    m,_=load(nm); o=fwd(m,b); p=torch.sigmoid(o['gate']).numpy(); top=o['card'].argmax(1).numpy(); ti=hand[np.arange(len(top)),top]; yc=cards[Z['y_card'][idx]]; P=y==1
    pc=o['cell'].argmax(1).numpy(); mx,my=XY[pc,0].numpy()*18,XY[pc,1].numpy()*32; hx,hy=Z['y_xy'][idx,0]*18,Z['y_xy'][idx,1]*32; d=np.hypot(mx-hx,my-hy)
    nll=torch.nn.functional.cross_entropy(o['cell'],cell_label(b['xy'].clamp(0,1),'floor'),reduction='none').numpy()
    print('==',nm); print('%-22s %5s | gate: human model share>.65 bal-acc | %5s card top1, x-bow share human/model, cell nll, median tile dist, >4 tiles'%('situation','n','plays'))
    for k,s in dict(ALL=np.ones(len(y),bool),**S).items():
        q=s&P; w=s&~P; ba=.5*((p[q]>.5).mean()+(p[w]<=.5).mean()) if q.any() and w.any() else np.nan
        print('%-22s %5d | %.2f %.2f %.2f %.2f | %4d %.2f  %.2f/%.2f  %.2f %.1f %.2f'%(k,s.sum(),y[s].mean(),p[s].mean(),(p[s]>.65).mean(),ba,q.sum(),(ti==yc)[q].mean(),(yc[q&hasx]=='x-bow').mean(),(ti[q&hasx]=='x-bow').mean(),nll[q].mean(),np.median(d[q]),(d[q]>4).mean()))
