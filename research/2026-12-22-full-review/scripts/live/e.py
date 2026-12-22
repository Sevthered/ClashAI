import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *; from fr import *
M={(m['run'],m['n']):m for m in allm()}
def at(run,n,t): 
    R=M[run,n]['recs']; return min(R,key=lambda r:abs(r['reads']['t_sec']-t))['t_host']
it=[('a26',at('auto26',8,t),f'm8 t{t}') for t in (144,146,150,160,164)]+[('a26',at('auto26',6,t),f'm6 t{t}') for t in (175,177,197.5,198)]+[('a26',at('auto26',5,249.6),'m5 249.6')]
sheet(it,sys.argv[1]+'/s1.png')
