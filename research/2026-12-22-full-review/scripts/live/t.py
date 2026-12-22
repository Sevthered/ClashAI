import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *; from fr import *
def at(run,n,t):
    m=[m for m in load(run) if m['n']==n][0]; return min(m['recs'],key=lambda r:abs(r['reads']['t_sec']-t))['t_host']
it=[]
for run,n,t in (('auto27',1,135.5),('auto25',8,118),('auto24',4,146)):
    h=at(run,n,t)
    for dt in (-1,-.5,0,1,2.2): it.append(('a'+run[4:],h+dt,f'{run[4:]}m{n} {dt}'))
sheet(it,sys.argv[1]+'/s6.png',w=320,cols=5,crop=(0,60,720,1100))
