from common import *
import torch.nn.functional as Fn
R='/private/tmp/claude-502/-Users-sebastian-ClashAI/bcaf9121-4e9e-4474-bc6c-356b440d8a5d/scratchpad/rev_inputs/'
class V:
    def __init__(s,n=None,seed=0):
        z=np.load(R+'val_rows.npz'); s.z={k:z[k] for k in z.files}; s.off=np.r_[0,np.cumsum(s.z['n'])]; N=len(s.z['sc'])
        s.idx=np.arange(N) if n is None or n>=N else np.sort(np.random.default_rng(seed).choice(N,n,replace=False))
        s.model=LivePolicy(CK,tau=.65).policy.model
    def ev(s,tokf=None,scf=None,pastf=None,bs=512,alt=None):
        z=s.z; tokall=z['tok'].copy() if tokf is None else tokf(z['tok'].copy()); P=[];C=[];CE=[];NL=[]
        sc=z['sc'].copy() if scf is None else scf(z['sc'].copy()); past=z['past'].copy() if pastf is None else pastf(z['past'].copy())
        for i in range(0,len(s.idx),bs):
            ix=s.idx[i:i+bs]; mu=64; tok=np.zeros((len(ix),mu,14),np.float32); mask=np.zeros((len(ix),mu),bool)
            for j,k in enumerate(ix):
                a=tokall[s.off[k]:s.off[k+1]]
                if tokf is not None: a=a[a[:,0]>=0]
                a=a[:mu]; tok[j,:len(a)]=a; mask[j,:len(a)]=True
            b=dict(tok=tok,mask=mask,sc=sc[ix],past=past[ix].astype(np.float32),**{k:z[k][ix].astype(np.int64) for k in('hand_card','hand_form','next_card','next_form','deck_card','deck_form')})
            m=mask.any(0).sum(); b['tok']=tok[:,:max(m,1)]; b['mask']=mask[:,:max(m,1)]
            b={k:torch.from_numpy(np.ascontiguousarray(v)) for k,v in b.items()}
            with torch.no_grad():
                enc=s.model.encode_gen(b); h=s.model.heads_gen(enc,b); P.append(torch.sigmoid(h['gate']).numpy())
                pos=h['card'].argmax(1); C.append(b['hand_card'].gather(1,pos[:,None])[:,0].numpy())
                y=torch.from_numpy(z['y_card'][ix].astype(np.int64)); hp=b['hand_card'].eq(y[:,None]).int().argmax(1)
                f=b['hand_form'].gather(1,hp[:,None])[:,0]
                lg=s.model.cell_logits_gen(enc,y.clamp(min=0),f); CE.append(lg.argmax(1).numpy())
                from pipeline.model_v3 import cell_label
                lab=cell_label(torch.from_numpy(z['y_xy'][ix]).clamp(0,1),'floor'); NL.append(Fn.cross_entropy(lg,lab,reduction='none').numpy())
        return dict(p=np.concatenate(P),c=np.concatenate(C),cell=np.concatenate(CE),nll=np.concatenate(NL))
    def rep(s,name,a,b,sel=None,tau=.65):
        z=s.z; g=z['y_gate'][s.idx]; y=z['y_card'][s.idx]; sel=np.ones(len(g),bool) if sel is None else sel; pl=(g==1)&sel; w=(g==0)&sel
        q=z['y_xy'][s.idx]*[18,32]
        def m(o):
            ll=-(np.log(np.clip(np.where(g==1,o['p'],1-o['p']),1e-6,1)))[sel].mean(); d=np.hypot(*(cxy(o['cell'])-q).T)
            return f"playrate@.65 {100*(o['p']>tau)[sel].mean():.1f} P(play|play row) {100*(o['p']>tau)[pl].mean():.1f} P(play|wait row) {100*(o['p']>tau)[w].mean():.1f} gateBCE {ll:.4f} card@1 {100*(o['c']==y)[pl].mean():.2f} cellNLL {o['nll'][pl].mean():.3f} cell<1t {100*(d<=1)[pl].mean():.1f}"
        d=np.hypot(*(cxy(a['cell'])-cxy(b['cell'])).T); f=(a['p']>tau)!=(b['p']>tau)
        print(f"== {name} n={sel.sum()} play rows {pl.sum()}\n  as trained: {m(a)}\n  changed   : {m(b)}\n  gate flips {100*f[sel].mean():.1f}% |dp| {abs(a['p']-b['p'])[sel].mean():.3f} dp {(b['p']-a['p'])[sel].mean():+.3f} card chg(play rows) {100*(a['c']!=b['c'])[pl].mean():.1f}% cell>1t {100*(d>1.01)[pl].mean():.1f}% >3t {100*(d>3)[pl].mean():.1f}%",flush=True)
