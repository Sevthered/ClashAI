import sys,numpy as np,torch
torch.set_num_threads(2)
sys.path[:0]=['.','research/2026-12-22-full-review/scripts/live']; import lib
import pipeline.live.agent as A
from pipeline.live.perception import Perception,Detection,Reads
name,hero,own,nxt,runs=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5].split(',')
if hero: A.XBOW30_ENGINE=[c if c!='Knight' else 'Knight@hero' for c in A.XBOW30_ENGINE]
pol=A.LivePolicy('models/gen_sweep_d256x4_s0.pt',tau=.65); key=Perception(A.XBOW30_BAB).key_of
P=[];E=[];S=[]
for run in runs:
  for m in lib.load(run):
    if len(m['recs'])<20: continue
    pol.new_match()
    for r in m['recs']:
        R=r['reads']; q=r['decision']
        us=[Detection(key.get(u[0]),u[1],u[2]/18,u[3]/32,u[4],u[0],held=h) for L,h in ((R['units'],False),([u for u in R.get('held_units',[]) if u[1]==1],True)) for u in L]
        x=Reads(True,R['timer_text'],R['timer_conf'],R['t_sec'],R['elixir'],R['hand'],R['ready'],R['next_card'],R['tower_hp'],us)
        if own: pol.show_own(x)
        fr=r['tower_frac']; d=pol.decide(x,fr,[f is None or f>0 for f in fr],q.get('opp_elixir',5.8))
        P.append(d['p_gate']); E.append(R['elixir'] or 0); S.append(any(d['allowed']))
        if q['play'] and r.get('accepted'):
            pol.done.append((q['tick'],q['slot'],q['x'],q['y']))
            if nxt: pol._slot_played(q['hand_pos'],q['card'])
            else:
                pol.played=getattr(pol,'played',[])
                if getattr(pol,'hand_mem',None): pol.hand_mem[q['hand_pos']]=None
                pol.next_mem=None
P,E,S=map(np.array,(P,E,S)); f=lambda m:'%.3f (n %d)'%((P[m]>=.65).mean(),m.sum())
print('%-26s pass 0.65: all playable %s | at 9-10 elixir %s, median gate there %.2f'%(name,f(S),f(S&(E>=9)),np.median(P[S&(E>=9)])))
