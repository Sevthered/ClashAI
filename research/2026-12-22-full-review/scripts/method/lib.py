import json,sys,numpy as np,torch
sys.path.insert(0,'/Users/sebastian/ClashAI')
torch.set_num_threads(4)
from pipeline.eval_gen import GenRows
from pipeline.model_gen import load_model, mirror_gen
from pipeline.model_v3 import cell_xy, cell_label, tile_of_cell, GRID_X, GRID_Y
import warnings; warnings.filterwarnings('ignore')
R='/Users/sebastian/ClashAI/models/'
CK=dict(live=R+'gen_sweep_d256x4_s0.pt',ft=R+'gen_ft_gen_d256x6_e12_s0_s0.pt',g6=R+'gen_d256x6_e12_s0.pt')
def load(name):
    m,st=load_model(CK[name],torch.device('cpu')); m.eval(); return m,st
z=np.load('ft.npz',allow_pickle=False); Z={k:z[k] for k in z.files if k!='meta'}; META=json.loads(str(z['meta'])); V=META['card_vocab']
rows=GenRows(Z,np.arange(len(Z['split'])),torch.device('cpu'))
val=np.where(Z['split']==1)[0]
XY=torch.tensor(np.array([cell_xy(c,'floor') for c in range(GRID_X*GRID_Y)]))
def fwd(m,b,card=None,form=None,bs=256):
    out={}
    n=len(b['sc'])
    with torch.no_grad():
        for s in range(0,n,bs):
            bb={k:v[s:s+bs] for k,v in b.items()}
            o=m(bb,card=(bb['card'] if card is None else card[s:s+bs]),form=(bb['form'] if form is None else form[s:s+bs]))
            for k in ('gate','card','cell','wait','value'): out.setdefault(k,[]).append(o[k])
    return {k:torch.cat(v) for k,v in out.items()}
def mirror(b):
    tok,sc,past,xy=mirror_gen(b['tok'],b['sc'],b['past'],b['xy']); return dict(b,tok=tok,sc=sc,past=past,xy=xy)
def tilemass(cell): # [B,2304]-> [B,32,18]
    return cell.softmax(-1).view(-1,GRID_Y//2,2,GRID_X//2,2).sum((2,4))
