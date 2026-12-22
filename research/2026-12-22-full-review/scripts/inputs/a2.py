from common import *
R='/private/tmp/claude-502/-Users-sebastian-ClashAI/bcaf9121-4e9e-4474-bc6c-356b440d8a5d/scratchpad/rev_inputs/'
L=pickle.load(open(R+'live.pkl','rb')); pol=LivePolicy(CK,tau=.65)
rows=[torow(pol,x['bs'],x['past']) for x in L]
pickle.dump(rows,open(R+'rows.pkl','wb'))
A=json.load(open(R+'ts_35k.json'));B=json.load(open(R+'ts_xbow.json'))
f=lambda q:f"{q['mean']:.3f}±{q['sd']:.3f} p10/50/90 {q['q'][2]:.2f}/{q['q'][4]:.2f}/{q['q'][6]:.2f} [{q['q'][0]:.2f},{q['q'][8]:.2f}]"
def q(a): 
    a=np.asarray(a,float); return dict(mean=float(a.mean()),sd=float(a.std()),q=[float(v) for v in np.quantile(a,[0,.01,.1,.25,.5,.75,.9,.99,1])])
sc=np.stack([r['sc'] for r in rows]); 
nm=['t','dbl','ot','el','el_ex','opp','opp_k']+['']*45+[f'{k}_{t}' for k in('hp','hpk','al') for t in('mK','mL','mR','eK','eL','eR')]
for j in list(range(7))+list(range(52,70)): print(f"sc{j:2d} {nm[j]:7s} 35k {f(A[f'sc{j}'])} | xb {f(B[f'sc{j}'])} | live {f(q(sc[:,j]))}")
for k in ('sc_slot_nonzero','alive_vs_hp','phase','el_frac_hist_play','el_frac_hist_wait','opp_el_by_t','play_share','play_share_by_el','hand_card_pad','next_card_pad','deck_card_pad','hand_form','next_form','deck_form','past_none','past_form','past_dt0_lt','ntok_gt64','zero_enemy','hp1_mine','hp1_enemy'): print(k,'\n  35k',A[k],'\n  xb ',B[k])
for k in ('el_play','el_wait','past_dt0','ntok','n_enemy','n_mine')+tuple(f'tok{j}' for j in range(1,14)): print(k,'35k',f(A[k]),'| xb',f(B[k]))
t=sc[:,0]*300; o=sc[:,5]*10
print('live opp by t',{a:round(float(o[(t>=a)&(t<a+30)].mean()),2) for a in range(0,300,30) if ((t>=a)&(t<a+30)).any()})
print('live phase',(t<120).mean(),((t>=120)&(t<180)).mean(),((t>=180)&(t<240)).mean(),(t>=240).mean(),t.max())
hc=np.stack([r['hand_card'] for r in rows]); print('live hand pad',(hc==0).mean(),'rows any',(hc==0).any(1).mean(),'next pad',np.mean([r['next_card']==0 for r in rows]),'dup hand',np.mean([len(set(h[h>0]))<(h>0).sum() for h in hc]),'next in hand',np.mean([r['next_card'] in r['hand_card'] for r in rows if r['next_card']]))
print('live forms',rows[0]['deck_card'],rows[0]['deck_form'])
pa=np.stack([r['past'] for r in rows]); h=pa[:,0,0]>0; dt=pa[:,0,4][h]
print('live past none',[(pa[:,i,0]==0).mean() for i in range(3)],f(q(dt)),{s:round((dt<s).mean(),3) for s in (.5,1,1.5,2,3)})
tk=[r['tok'][r['mask']] for r in rows]; n=np.array([len(a) for a in tk]); T=np.concatenate(tk)
print('live ntok',f(q(n)),'enemy',f(q([ (a[:,2]>0).sum() for a in tk])),'mine',f(q([ (a[:,1]>0).sum() for a in tk])),'zero enemy',np.mean([(a[:,2]>0).sum()==0 for a in tk]))
for j in range(1,14): print('live tok',j,f(q(T[:,j])))
# classes
names=[vocab.name_of(i) if hasattr(vocab,'name_of') else None for i in range(5)]
inv={v:k for k,v in vocab._ID.items()}
ca=np.array(A['cls_enemy']);cb=np.array(B['cls_enemy']);le=np.bincount(T[T[:,2]>0,0].astype(int),minlength=len(ca)); lm=np.bincount(T[T[:,1]>0,0].astype(int),minlength=len(ca)); cm=np.array(B['cls_mine'])
print('ENEMY live classes: name live% 35k% xb%')
for i in np.argsort(-le)[:75]:
    if le[i]: print(f"{inv.get(i)}:{100*le[i]/le.sum():.2f}/{100*ca[i]/ca.sum():.2f}/{100*cb[i]/cb.sum():.2f}",end='  ')
print('\nlive but training35k<50:',[(inv[i],int(le[i]),int(ca[i])) for i in range(len(ca)) if le[i] and ca[i]<50])
print('train>0.3% but live 0:',[(inv[i],round(100*ca[i]/ca.sum(),2)) for i in range(len(ca)) if ca[i]/ca.sum()>.003 and le[i]==0])
print('train all classes never live',[(inv[i],int(ca[i])) for i in range(len(ca)) if ca[i]>0 and le[i]==0])
print('MINE: ',[(inv[i],round(100*lm[i]/lm.sum(),2),round(100*cm[i]/cm.sum(),2),round(lm[i]/len(rows),3),round(cm[i]/B['n'],3)) for i in np.argsort(-(cm)) if lm[i] or cm[i]])
