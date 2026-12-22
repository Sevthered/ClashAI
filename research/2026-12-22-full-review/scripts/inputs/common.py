import json, sys, pickle, numpy as np, torch, warnings
warnings.filterwarnings("ignore"); torch.set_num_threads(4)
sys.path.insert(0,'/Users/sebastian/ClashAI')
from pipeline import obs_contract as OC, vocab
from pipeline.live.agent import LivePolicy, OPP_ELIXIR_PRIOR
from pipeline.live import perception as P
from pipeline.live.perception import Detection, Reads
from pipeline.model_v3 import cell_xy
from pipeline.dataset import _past
import pipeline.e1_eval as E
CK='models/gen_sweep_d256x4_s0.pt'
def keyof():
    gd=P.game_data(); info=gd['units']; k={}
    for u in P.detector_units():
        if u in P.UNIT_ALIASES: k[u]=P.UNIT_ALIASES[u]; continue
        if u not in info: k[u]=None; continue
        gn=info[u].get('game_name') or ''
        k[u]=next((c for c in (vocab.engine_key(gn) if gn else None,u) if c and c in vocab._ID),None)
    return k
KEY=keyof()
def live(tags=('auto24','auto25','auto26','auto27'), pol=None):
    """yield dict(tag,m,rec,reads,bs,past,row) in order"""
    pol=pol or LivePolicy(CK,tau=0.65)
    out=[]
    for tag in tags:
        m=0
        for l in open(f'data/live_logs/{tag}.jsonl'):
            r=json.loads(l)
            if r.get('event')=='match_start': m+=1; pol.new_match(); continue
            if 'reads' not in r: continue
            R=r['reads']; 
            us=[Detection(KEY.get(u[0]),u[1],u[2]/18,u[3]/32,u[4],u[0]) for u in R['units']]+[Detection(KEY.get(u[0]),u[1],u[2]/18,u[3]/32,u[4],u[0],held=True) for u in R.get('held_units',[])]
            rd=Reads(True,R['timer_text'],R['timer_conf'],R['t_sec'],R['elixir'],R['hand'],R['ready'],R['next_card'],R['tower_hp'],us)
            f=r['tower_frac']; al=[not(x is not None and x<=0) for x in f]
            d=r['decision']
            bs=pol.board(rd,f,al,d.get('opp_elixir',OPP_ELIXIR_PRIOR))
            tick=int(round(bs.t_sec*20)); past=_past(pol.done,tick)
            out.append(dict(tag=tag,m=m,rec=r,rd=rd,bs=bs,past=past,done=list(pol.done)))
            if d.get('play') and r.get('accepted'):
                pol.done.append((d['tick'],d['slot'],d['x'],d['y'])); pol._forget_slot(d['hand_pos'])
    return pol,out
def torow(pol,bs,past):
    tok,mask,sc=OC.to_tokens(bs,pol.E.MAX_U)
    return pol.policy.row(tok,mask,sc,past,pol.slot_card,pol.slot_form)
def run(pol,rows,allowed=None,bs=256,cells=True,tau=0.65):
    """p, card slot (argmax over allowed), cell for that slot, card logits, """
    ps=[];cs=[];ce=[];cl=[]
    for i in range(0,len(rows),bs):
        rr=rows[i:i+bs]
        enc,h,p,hand=pol.policy.forward_batch(rr)
        a=hand if allowed is None else (hand & allowed[i:i+bs])
        lg=h['card'].masked_fill(~torch.from_numpy(a),float('-inf'))
        c=lg.argmax(1); c[~torch.from_numpy(a.any(1))]=-1
        ps+=p; cs+=c.tolist(); cl.append(h['card'].numpy())
        if cells:
            with torch.no_grad(): ce+=pol.policy.cell_logits(enc,c.clamp(min=0)).argmax(1).tolist()
    return np.array(ps),np.array(cs),np.array(ce),np.concatenate(cl)
def cxy(ce,grid='floor'):
    ce=np.asarray(ce); return np.stack([(ce%36+.5)/2,(ce//36+.5)/2],1)
def cmp(name,base,alt,allowed,tau=0.65):
    p0,c0,e0,_=base; p1,c1,e1,_=alt
    aff=allowed.any(1); play0=(p0>tau)&aff; play1=(p1>tau)&aff
    both=play0&play1; same=c0==c1
    d=np.hypot(*(cxy(e0)-cxy(e1)).T)
    s=both&same
    print(f"{name:44s} play% {100*play0[aff].mean():5.1f}->{100*play1[aff].mean():5.1f} flips {100*(play0!=play1)[aff].mean():4.1f}% | plays lost {100*(play0&~play1).sum()/play0.sum():4.1f}% card chg|play0 {100*(~same)[play0].mean():4.1f}% | cell>1t {100*(d[s]>1.01).mean():4.1f}% >3t {100*(d[s]>3).mean():4.1f}% (n={int(s.sum())}) dp {np.mean((p1-p0)[aff]):+.3f} |dp| {np.mean(abs(p1-p0)[aff]):.3f}",flush=True)
