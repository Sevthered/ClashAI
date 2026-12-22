import pickle,numpy as np,sys
sys.path.insert(0,'/Users/sebastian/ClashAI')
R='/private/tmp/claude-502/-Users-sebastian-ClashAI/bcaf9121-4e9e-4474-bc6c-356b440d8a5d/scratchpad/rev_inputs/'
L=pickle.load(open(R+'live.pkl','rb')); k=0
for x in L:
    d=x['rec']['decision']
    if d.get('play') and x['rec'].get('accepted') is False:
        k+=1
        if k<60 and (k%4==0 or k<12): print(x['tag'],x['m'],round(x['bs'].t_sec,1),d['card'],'xy',round(d['x']*18,2),round(d['y']*32,2),'el',x['rec']['reads']['elixir'],'hand',x['rec']['reads']['hand'],'rule',d.get('rule'),'frac',[round(f,2) for f in x['rec']['tower_frac']],'cellpx',x['rec'].get('cell_px'),x['rec'].get('card_px'))
z=dict(np.load(R+'val_rows.npz')); g=(z['y_gate']==1)&(z['past'][:,0,0]>0); d=z['past'][:,0,4]; e=z['sc'][:,3]*10; t=z['sc'][:,0]*300
for nm,P in(('live26+27',[x for x in L if x['tag'] in('auto26','auto27') and x['rec']['decision'].get('play') and x['rec'].get('accepted') and x['done'] and not x['rec']['decision'].get('rule')]),):
    dl=np.array([x['rec']['decision']['tick']/20-x['done'][-1][0]/20 for x in P]); el=np.array([x['rec']['reads']['elixir'] or 0 for x in P]); tl=np.array([x['bs'].t_sec for x in P])
    for a,b in((0,1.5),(1.5,3),(3,6),(6,99)):
        print(f'gap {a}-{b}s: live share {((dl>=a)&(dl<b)).mean():.2f} el {el[(dl>=a)&(dl<b)].mean():.2f}+.5 | human share {((d[g]>=a)&(d[g]<b)).mean():.2f} el {e[g][(d[g]>=a)&(d[g]<b)].mean():.2f}')
