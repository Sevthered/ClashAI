import numpy as np, json, sys
z=np.load(sys.argv[1]); out={}
sc=z['sc']; g=z['y_gate']; n=len(sc); out['n']=n; out['play_share']=float(g.mean())
t=sc[:,0]*300
def q(a): 
    a=np.asarray(a,float); return dict(mean=float(a.mean()),sd=float(a.std()),q=[float(v) for v in np.quantile(a,[0,.01,.1,.25,.5,.75,.9,.99,1])])
for j in list(range(7))+list(range(52,70)):
    out[f'sc{j}']=q(sc[:,j]); out[f'sc{j}_uniq']=int(len(np.unique(sc[:200000,j])))
out['sc_slot_nonzero']=int(np.count_nonzero(sc[:,7:52]))
out['alive_vs_hp']=float(np.mean((sc[:,52:58]>0)==(sc[:,64:70]>0)))
e=sc[:,3]*10
out['el_play']=q(e[g==1]); out['el_wait']=q(e[g==0])
out['el_frac_hist_play']=np.histogram(e[(g==1)&(e<9.99)]%1,10,(0,1))[0].tolist(); out['el_frac_hist_wait']=np.histogram(e[(g==0)&(e<9.99)]%1,10,(0,1))[0].tolist()
out['phase']={k:float(v) for k,v in dict(reg=(t<120).mean(),dbl=((t>=120)&(t<180)).mean(),ot=((t>=180)&(t<240)).mean(),ot2=(t>=240).mean(),max=t.max()).items()}
out['opp_el_by_t']={str(a):float((sc[(t>=a)&(t<a+30),5]*10).mean()) for a in range(0,300,30) if ((t>=a)&(t<a+30)).any()}
out['play_share_by_el']={str(k):float(g[(e>=k)&(e<k+1)].mean()) for k in range(0,11) if ((e>=k)&(e<k+1)).any()}
for k in ('hand_card','next_card','deck_card'):
    a=z[k]; out[k+'_pad']=float((a==0).mean())
for k in ('hand_form','next_form','deck_form'): out[k]=np.bincount(z[k].ravel(),minlength=4).tolist()
p=z['past']; out['past_none']=[float((p[:,i,0]==0).mean()) for i in range(3)]; out['past_dt0']=q(p[p[:,0,0]>0,0,4])
out['past_form']=np.bincount(p[...,1].astype(int).ravel(),minlength=4).tolist()
dt=p[:,0,4]; h=p[:,0,0]>0
out['past_dt0_lt']={str(s):float((dt[h]<s).mean()) for s in (.5,1,1.5,2,3)}
off=z['off']; nt=np.diff(off); out['ntok']=q(nt); out['ntok_gt64']=int((nt>=64).sum())
tok=z['tok']; 
for j in range(1,14): out[f'tok{j}']=q(tok[:4000000,j])
cls=tok[:,0].astype(int)
out['cls_mine']=np.bincount(cls[tok[:,1]>0],minlength=400).tolist(); out['cls_enemy']=np.bincount(cls[tok[:,2]>0],minlength=400).tolist()
rr=np.repeat(np.arange(n),nt)
ne=np.bincount(rr[tok[:,2]>0],minlength=n); nm=np.bincount(rr[tok[:,1]>0],minlength=n)
out['n_enemy']=q(ne); out['n_mine']=q(nm); out['zero_enemy']=float((ne==0).mean())
hp=tok[:,6]; out['hp1_mine']=float((hp[tok[:,1]>0]>=.999).mean()); out['hp1_enemy']=float((hp[tok[:,2]>0]>=.999).mean())
json.dump(out,open(sys.argv[2],'w'))
