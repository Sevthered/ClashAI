import pickle,numpy as np,json,os,glob,sys
sys.path.insert(0,'/Users/sebastian/ClashAI')
R='/private/tmp/claude-502/-Users-sebastian-ClashAI/bcaf9121-4e9e-4474-bc6c-356b440d8a5d/scratchpad/rev_inputs/'
L=pickle.load(open(R+'live.pkl','rb'))
from collections import Counter
for tag in('auto24','auto25','auto26','auto27'):
    P=[x for x in L if x['tag']==tag and x['rec']['decision'].get('play') and x['rec'].get('accepted')]
    un=sum(1 for x in L if x['tag']==tag and x['rec']['decision'].get('play') and x['rec'].get('accepted') is False)
    g=[x for x in P if not x['rec']['decision'].get('rule')]
    dt=np.array([x['rec']['decision']['tick']/20-x['done'][-1][0]/20 if x['done'] else 99 for x in P]); mg=np.array([not x['rec']['decision'].get('rule') for x in P])
    e=np.array([x['rec']['reads']['elixir'] or 0 for x in P]).astype(float)
    print(tag,'accepted',len(P),'unconfirmed',un,'model gate',mg.sum(),'| of model plays, <1.5s after last',(dt[mg]<1.5).mean().round(3),'<3s',(dt[mg]<3).mean().round(3),'<5',(dt[mg]<5).mean().round(3),'el at play all/model',e.mean().round(2),e[mg].mean().round(2))
    print('   unconfirmed by card',Counter(x['rec']['decision']['card'] for x in L if x['tag']==tag and x['rec']['decision'].get('play') and x['rec'].get('accepted') is False), 'all', Counter(x['rec']['decision']['card'] for x in P))
z=dict(np.load(R+'val_rows.npz')); g=z['y_gate']==1; d=z['past'][:,0,4][g&(z['past'][:,0,0]>0)]
print('train human plays after last play <1.5',(d<1.5).mean(),'<3',(d<3).mean(),'<5',(d<5).mean(),'el',(z['sc'][g,3]*10).mean(), 'by phase <120', (z['sc'][g&(z['sc'][:,0]<.4),3]*10).mean())
n=np.array([(x['bs'].t_sec) for x in L])
# human gap: next play interval overall
