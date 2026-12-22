"""(1) gate with my just-played unit added; my elixir advanced. (2) pocket side test on held-out human pocket plays."""
import json,sys,numpy as np,torch
sys.path[:0]=['.','research/2026-12-22-auto26-live']
import compare as c
from pipeline import obs_contract as OC, e1_eval as E
from pipeline.live.agent import LivePolicy,XBOW30_BAB
from pipeline.live.perception import Perception,Detection,Reads
from pipeline.dataset import _past
from pipeline.model_v3 import cell_xy
pol=LivePolicy('models/gen_sweep_d256x4_s0.pt',tau=.65); key_of=Perception(XBOW30_BAB).key_of
UN={'knight':[('knight',0,0)],'tesla':[('tesla',0,0)],'x_bow':[('x_bow',0,0)],'archers':[('archer',-.5,0),('archer',.5,0)],'skeletons':[('skeleton',-.5,0),('skeleton',.5,0),('skeleton',0,.6)],'electro_spirit':[('electro_spirit',0,0)]}
rows=[];meta=[]
for run in('auto26','auto27'):
    for m in c.matches(run):
        if len(m)<20: continue
        pol.new_match(); done=[]
        for r in m:
            R=r['reads']; q=r['decision']
            if R['t_sec'] is None: continue
            us=[Detection(key_of.get(u[0]),u[1],u[2]/18,u[3]/32,u[4],u[0]) for u in R['units']+R.get('held_units',[])]
            rec=[d for d in done if 0<r['t_host']-d[0]<=2.6]
            add=[]
            for t0,card,x,y,*_ in rec:
                for n,dx,dy in UN.get(card,[]):
                    if not any(u.side==0 and u.bab==n and np.hypot(u.x*18-x,u.y*32-y)<3 for u in us): add.append(Detection(key_of.get(n),0,(x+dx)/18,(y+dy)/32,.9,n))
            hm,nm,le=getattr(pol,'hand_mem',None),getattr(pol,'next_mem',None),pol.last_elixir
            alive=[f>0 for f in r['tower_frac']]
            for k,U in enumerate((us,us+add)):
                pol.hand_mem,pol.next_mem,pol.last_elixir=hm,nm,le
                bs=pol.board(Reads(True,R['timer_text'],R['timer_conf'],R['t_sec'],R['elixir'],R['hand'],R['ready'],R['next_card'],R['tower_hp'],U),r['tower_frac'],alive,q.get('opp_elixir',5))
                tok,mask,sc=OC.to_tokens(bs,pol.E.MAX_U); rows.append(pol.policy.row(tok,mask,sc,_past([(d[4],d[5],d[2]/18,d[3]/32) for d in done],q['tick']),pol.slot_card,pol.slot_form))
            meta.append((q['p_gate'],len(add),q['play'] and q.get('why')=='gate' and not q.get('rule') and r.get('accepted',False),R['elixir']))
            if q['play'] and r.get('accepted'):
                done.append((r['t_host'],q['card'],q['x']*18,q['y']*32,q['tick'],q['slot'])); pol._forget_slot(q['hand_pos'])
P=[]
for a in range(0,len(rows),256): P+=pol.policy.forward_batch(rows[a:a+256],pol.device)[2]
P=np.array(P).reshape(-1,2); L=np.array([m[0] for m in meta]); A=np.array([m[1]>0 for m in meta]); G=np.array([bool(m[2]) for m in meta])
print('states',len(L),'| my replay = logged gate within 0.02:',np.mean(abs(P[:,0]-L)<.02).round(3))
print('states with a missing own unit',A.mean().round(3),'| gate>=0.65 there: as seen %.3f, unit added %.3f'%(np.mean(P[A,0]>=.65),np.mean(P[A,1]>=.65)))
print('accepted model-gate plays',G.sum(),'| would not fire with the unit shown',(G&(P[:,1]<.65)&(P[:,0]>=.65)).sum())
z=np.load('data/gen/xbow30_ft_ws80.npz',allow_pickle=True); V=json.loads(str(z['meta']))['card_vocab']; Z={k:z[k] for k in('sc','tok','off','past','hand_card','hand_form','next_card','next_form','deck_card','deck_form','y_card','y_gate','y_xy','split')}
al=Z['sc'][:,64:70]>.5; ix=np.where((Z['y_gate']==1)&(Z['split']==1)&(al[:,4]!=al[:,5])&(Z['y_xy'][:,1]<14.5/32)&~np.isin(Z['y_card'],[V.index('fireball'),V.index('the-log')]))[0]
def row(i):
    tok=np.zeros((E.MAX_U,14),np.float32);a,b=Z['off'][i],Z['off'][i+1];n=min(b-a,E.MAX_U);tok[:n]=Z['tok'][a:a+n];mask=np.zeros(E.MAX_U,bool);mask[:n]=True
    return dict(tok=tok,mask=mask,sc=Z['sc'][i].astype(np.float32),past=Z['past'][i],**{k:np.asarray(Z[k][i]).astype(np.int64) for k in('hand_card','hand_form','next_card','next_form','deck_card','deck_form')})
for ck in('models/gen_sweep_d256x4_s0.pt','models/gen_d256x6_e12_s0.pt','models/gen_ft_gen_d256x6_e12_s0_s0.pt'):
    p,info=E.load_policy(ck); rs=[row(i) for i in ix]; b={k:torch.from_numpy(np.stack([r[k] for r in rs])) for k in E.gen_row_keys(p.model) if k in rs[0]}
    fm=torch.tensor([int(Z['hand_form'][i][list(Z['hand_card'][i]).index(Z['y_card'][i])]) if Z['y_card'][i] in Z['hand_card'][i] else 0 for i in ix])
    with torch.no_grad(): lg=p.model.cell_logits_gen(p.model.encode_gen(b),torch.from_numpy(Z['y_card'][ix].astype(np.int64)),fm).numpy()
    xy=np.array([cell_xy(k,info['grid']) for k in lg.argmax(1)]); en=xy[:,1]<15/32; dead=~al[ix,4]; wrong=(xy[:,0]<.5)!=dead
    print(ck.split('/')[-1],'held-out human pocket plays',len(ix),'| top cell in enemy half',en.sum(),'| on the STANDING tower side',(en&wrong).sum())
