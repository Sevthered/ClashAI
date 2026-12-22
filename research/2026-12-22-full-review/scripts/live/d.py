import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
sys.path.insert(0,'/Users/sebastian/ClashAI')
from pipeline.live.agent import TowerTracker,MY_KING_FULL
# replay the CURRENT tracker over logged reads; list low spells: tracked much lower than later sustained reading
for m in allm():
    if m['run']=='auto27' and m['n']==4: pass
    T=TowerTracker(my_king_max=MY_KING_FULL); out=[]
    for r in m['recs']:
        f,a=T.update(r['reads']['tower_hp'],r['t_host']); out.append((r['reads']['t_sec'],r['t_host'],f,r['reads']['tower_hp'],r['tower_frac'],r['_line']))
    for i in range(6):
        # episodes: rise>0.05
        for k in range(1,len(out)):
            a,b=out[k-1][2][i],out[k][2][i]
            if a is not None and b is not None and b-a>0.05:
                # start of low
                s=k-1
                while s>0 and out[s][2][i] is not None and out[s][2][i]<=b-0.05: s-=1
                print(m['run'],m['n'],'tw',i,'false low %.1f-%.1f (%.1fs)'%(out[s+1][0],out[k][0],out[k][1]-out[s+1][1]),'frac',round(out[s][2][i] or 0,2),'->',round(out[s+1][2][i],2),'->',round(b,2),'raws',[x[3][i] for x in out[max(0,s-1):s+4]],'..',[x[3][i] for x in out[k-2:k+1]],'line',out[s+1][5])
