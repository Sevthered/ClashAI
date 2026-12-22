import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0]);sys.path.insert(0,'/Users/sebastian/ClashAI')
from fr import *; from lib import *; import numpy as np
from pipeline.live.perception import Perception; from pipeline.live.agent import XBOW30_BAB,TowerTracker
p=Perception(XBOW30_BAB)
L={(m['run'],r['_line']):r for m in allm() for r in m['recs']}
it=[]
for run,line,i in (('auto24',3005,5),('auto24',3060,5),('auto26',2826,4),('auto26',1752,5),('auto25',631,1)):
    r=L[run,line]; f=near('a'+run[4:],r['t_host']+.1); 
    for _ in range(2): q=p.read_towers(__import__('pipeline.live.perception',fromlist=['to_ref']).to_ref(np.asarray(Image.open(f).convert('RGB'))))
    print(run,line,'t %.1f'%r['reads']['t_sec'],'logged',r['reads']['tower_hp'][i],'current reader',q[i],os.path.basename(f)); it.append(('a'+run[4:],r['t_host']+.1,f'{run} {line}'))
sheet(it,sys.argv[1]+'/s7.png',w=400,cols=5,crop=(0,150,720,900))
T=TowerTracker(); t=0
for v in (3052,3052,1623,1623,151,151): f,a=T.update([None]*4+[v,3052],t); t+=.5; print(v,round(f[4],3))
