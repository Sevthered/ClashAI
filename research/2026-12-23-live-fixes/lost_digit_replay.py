import sys,collections
sys.path[:0]=['.','research/2026-12-22-full-review/scripts/live']; import lib
from pipeline.live.agent import TowerTracker as T, MY_KING_FULL
def lost(v,ref):
    if ref is None: return False
    s,r=str(int(v)),str(int(round(ref)))
    if len(r)<4 or len(s)!=len(r)-1: return False
    if not KING and s[0]!=r[0]: return False
    return any(int(s[:k]+d+s[k:])<=ref for k in range(len(s)+1) for d in '0123456789' if (k or d!='0'))
KING=False
class N(T):
    log=None
    @staticmethod
    def dropped_digit(v,ref): return T.dropped_digit(v,ref) or lost(v,ref)
for run in ('auto23','auto24','auto25','auto26','auto27'):
  for m in lib.load(run):
    if len(m['recs'])<20: continue
    a,b=T(my_king_max=MY_KING_FULL),N(my_king_max=MY_KING_FULL); ep={}
    for r in m['recs']:
        hp=r['reads']['tower_hp']; t=r['t_host']
        if t is None: continue
        fa,_=a.update(hp,t); fb,_=b.update(hp,t)
        for i in range(6):
            x,y=fa[i],fb[i]
            if x is not None and y is not None and y-x>.1: ep.setdefault(i,[]).append((t,r['reads']['t_sec'],hp[i],round(x,2),round(y,2)))
    for i,e in ep.items():
        g=[[e[0]]]
        for q in e[1:]:
            (g[-1].append(q) if q[0]-g[-1][-1][0]<6 else g.append([q]))
        for h in g:
            print(run,'m',m['n'],'tower',i,'t %.0f-%.0f'%(h[0][1],h[-1][1]),'old',h[0][3],'new',h[0][4],'->',h[-1][3:],'reads',list(collections.Counter(str(q[2]) for q in h).items())[:7])
