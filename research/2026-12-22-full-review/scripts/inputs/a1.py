from common import *
pol,L=live()
pickle.dump([dict(tag=x['tag'],m=x['m'],rec=x['rec'],bs=x['bs'],past=x['past'],done=x['done'],rd=x['rd']) for x in L],open('/private/tmp/claude-502/-Users-sebastian-ClashAI/bcaf9121-4e9e-4474-bc6c-356b440d8a5d/scratchpad/rev_inputs/live.pkl','wb'))
rows=[torow(pol,x['bs'],x['past']) for x in L]
p,c,e,_=run(pol,rows,cells=True)
lp=np.array([x['rec']['decision']['p_gate'] for x in L]); tg=np.array([x['tag'] for x in L])
for t in np.unique(tg):
    k=tg==t; print(t,k.sum(),'|p-logp| median',np.median(abs(p-lp)[k]),'<0.005:',np.mean(abs(p-lp)[k]<0.005), 'mean p',lp[k].mean())
print(len(L))
print('rounding resid cases', [ (L[i]['tag'],L[i]['m'],L[i]['bs'].t_sec,p[i],lp[i]) for i in np.where((tg!='auto25')&(abs(p-lp)>0.05))[0][:12]])
