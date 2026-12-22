from dl import *
bb=pickle.load(open(R+'lbase.pkl','rb')); tg=np.array([x['tag'] for x in L]); real=np.array([bool(x['rec'].get('accepted')) and not x['rec']['decision'].get('rule') for x in L])
K=np.where(real)[0]; 
def var(i,own,elx):
    x=L[i]; b=pend(x,2.6)[0] if own else x['bs']; return torow(pol,el(b) if elx else b,x['past'])
o=run(pol,[var(i,1,0) for i in K],al[K]); oe=run(pol,[var(i,1,1) for i in K],al[K])
E=np.array([L[i]['rec']['reads']['elixir'] if L[i]['rec']['reads']['elixir'] is not None else np.nan for i in K]); gap=np.array([L[i]['bs'].t_sec-L[i]['done'][-1][0]/20 if L[i]['done'] else 99 for i in K])
for t in('auto26','auto27'):
    k=tg[K]==t; b=bb[0][K]>.65; c=k&b&(o[0]<=.65); ce=k&b&(oe[0]<=.65)
    print(t,'accepted model plays',k.sum(),'reproduced',(k&b).sum(),'| cancelled with own unit shown',c.sum(),round(c.sum()/(k&b).sum(),3),'median elixir there',np.nanmean(E[c]).round(2),'others',np.nanmean(E[k&~c]).round(2),'| own unit + elixir at landing: cancelled',round(ce.sum()/(k&b).sum(),3), '| of plays <2.6s after last:',(k&(gap<2.6)).sum(),'cancelled',(c&(gap<2.6)).sum())
