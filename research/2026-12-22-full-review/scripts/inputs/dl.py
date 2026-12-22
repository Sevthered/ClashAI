from common import *
from dataclasses import replace as rep
from pipeline.opp_elixir_count import regen_between
R='/private/tmp/claude-502/-Users-sebastian-ClashAI/bcaf9121-4e9e-4474-bc6c-356b440d8a5d/scratchpad/rev_inputs/'
L=[x for x in pickle.load(open(R+'live.pkl','rb')) if x['tag']!='auto24']; pol=LivePolicy(CK,tau=.65)
al=np.array([x['rec']['decision']['allowed'] for x in L],bool)
CN={s:c for c,s in pol.slot_of_bab.items()}
UC={'x_bow':('x_bow',1),'tesla':('tesla',1),'knight':('knight',1),'archers':('archers',2),'skeletons':('skeletons',3),'electro_spirit':('electro_spirit',1)}
OFF={1:[(0,0)],2:[(-.5,0),(.5,0)],3:[(0,-.5),(-.5,.4),(.5,.4)]}
def pend(x,T=3.0):
    bs=x['bs']; t=bs.t_sec; add=[]
    for tk,s,px,py in x['done']:
        dt=t-tk/20
        if not 0<dt<=T: continue
        c=CN[s]
        if c not in UC: continue
        k,n=UC[c]; i=vocab._ID[k]
        if c=='electro_spirit' and dt>2.3: continue
        have=[u for u in bs.units if u.side==0 and u.cls==i and np.hypot((u.x-px)*18,(u.y-py)*32)<4]
        if not have: add+=[OC.Unit(i,0,px+a/18,py+b/32,1.0,None,None,1.0) for a,b in OFF[n]]
    return rep(bs,units=bs.units+tuple(add)),bool(add)
def ownlead(i,H=1.3):
    x=L[i]; bs=x['bs']
    if i==0 or L[i-1]['m']!=x['m'] or L[i-1]['tag']!=x['tag']: return bs
    pb=L[i-1]['bs']; dt=bs.t_sec-pb.t_sec
    if not 0<dt<=2.5: return bs
    out=[]
    for u in bs.units:
        if u.side==0 and vocab.UNIT_VOCAB[u.cls] not in('tesla','x_bow'):
            c=[p for p in pb.units if p.side==0 and p.cls==u.cls and np.hypot((u.x-p.x)*18,(u.y-p.y)*32)<=2]
            if c:
                p=min(c,key=lambda p:np.hypot((u.x-p.x)*18,(u.y-p.y)*32)); vx,vy=(u.x-p.x)*18/dt,(u.y-p.y)*32/dt; sp=np.hypot(vx,vy); k=min(1,3/sp) if sp else 0
                u=rep(u,x=float(np.clip(u.x+vx*k*H/18,0,1)),y=float(np.clip(u.y+vy*k*H/32,0,1)))
        out.append(u)
    return rep(bs,units=tuple(out))
def clock(bs,H=1.3):
    t=bs.t_sec+H; d,o=OC._phase(t); return rep(bs,t_sec=t,double_elixir=d,overtime=o)
def el(bs,H=1.3): return rep(bs,my_elixir=min(10,bs.my_elixir+regen_between(bs.t_sec*20,(bs.t_sec+H)*20)))
def op(bs,H=1.3): return rep(bs,opp_elixir=min(10,bs.opp_elixir+regen_between(bs.t_sec*20,(bs.t_sec+H)*20)))
def pdt(p,H=1.3): p=p.copy(); p[p[:,0]>=0,3]+=H; return p
def ownhold(i):
    x=L[i]; bs=x['bs']; add=[]
    for j in (i-1,i-2):
        if j<0 or L[j]['m']!=x['m'] or L[j]['tag']!=x['tag'] or not 0<bs.t_sec-L[j]['bs'].t_sec<=2: break
        for p in L[j]['bs'].units:
            if p.side==0 and not any(u.side==0 and u.cls==p.cls and np.hypot((u.x-p.x)*18,(u.y-p.y)*32)<=3 for u in bs.units+tuple(add)): add.append(p)
    return rep(bs,units=bs.units+tuple(add)),bool(add)
