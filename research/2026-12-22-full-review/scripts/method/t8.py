from lib import *
# X-Bow on held-out one-tower-down rows AFTER the clock where labels are cleaner; plus gate/robustness to one missed enemy
rng=np.random.default_rng(8); idx=np.sort(rng.choice(val,1500,replace=False)); b=rows.batch(idx)
en=(b['tok'][...,2]>.5)&b['mask']; has=en.any(1)
def drop(b):
    mk=b['mask'].clone()
    for i in range(len(mk)):
        e=torch.where(en[i])[0]
        if len(e): mk[i,e[int(rng.integers(len(e)))]]=False
    # compact is not needed: masked tokens are ignored
    t=b['tok'].masked_fill(~mk.unsqueeze(-1),0.); return dict(b,tok=t,mask=mk)
for nm in sys.argv[1:]:
    m,_=load(nm); o=fwd(m,b); q=fwd(m,drop(b)); p=torch.sigmoid(o['gate'])[has]; r=torch.sigmoid(q['gate'])[has]
    print(nm,'one random enemy missed: n',int(has.sum()),'mean|dp| %.3f gate flips@.65 %.3f top card changes %.3f'%((p-r).abs().mean(),((p>.65)!=(r>.65)).float().mean(),(o['card'].argmax(1)!=q['card'].argmax(1))[has].float().mean()))
