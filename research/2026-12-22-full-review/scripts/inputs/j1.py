import pickle,numpy as np,sys,collections
sys.path.insert(0,'/Users/sebastian/ClashAI')
from pipeline import vocab
R='/private/tmp/claude-502/-Users-sebastian-ClashAI/bcaf9121-4e9e-4474-bc6c-356b440d8a5d/scratchpad/rev_inputs/'
L=pickle.load(open(R+'live.pkl','rb'))
for c in('tesla','x_bow'):
    rowz=[]
    for i,x in enumerate(L):
        d=x['rec']['decision']
        if not(d.get('play') and x['rec'].get('accepted') and d['card']==c): continue
        q=[]
        for y in L[i+1:i+25]:
            if y['m']!=x['m']: break
            if y['bs'].t_sec-x['bs'].t_sec<3: continue
            for u in y['bs'].units:
                if u.side==0 and u.cls==vocab._ID[c] and np.hypot((u.x-d['x'])*18,(u.y-d['y'])*32)<2.6: q.append(((u.x-d['x'])*18,(u.y-d['y'])*32))
        if len(q)>=3: m=np.median(q,0); rowz.append((x['tag'],round(d['x']*18,1),round(d['y']*32,1),*m.round(2),x['rec']['cell_px'][0],d.get('rule'),len(q)))
    A=np.array([[r[1],r[2],r[3],r[4]] for r in rowz]); print(c,'plays',len(A),'dx hist',np.histogram(A[:,2],[-2.6,-1.5,-1.25,-1,-.75,-.5,-.25,0,.25,.5,.75,1,2.6]),'dy',np.histogram(A[:,3],[-2.6,-1.25,-.75,-.5,-.25,0,.25,.75,2.6]))
    for xs in np.unique(A[:,0]): k=A[:,0]==xs; print('  tap x',xs,'n',k.sum(),'dx med',np.median(A[k,2]).round(2),'min/max',A[k,2].min(),A[k,2].max())
