import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *; from fr import *
def at(run,n,t):
    m=[m for m in load(run) if m['n']==n][0]; return min(m['recs'],key=lambda r:abs(r['reads']['t_sec']-t))['t_host']
sheet([('a'+run[4:],at(run,n,t),f'{run[4:]}m{n} t{t}') for run,n,t in (('auto27',2,95),('auto27',2,105),('auto27',2,115),('auto27',4,76),('auto27',6,111),('auto27',7,68),('auto27',1,108),('auto27',7,72))],sys.argv[1]+'/s5.png',w=300,cols=4)
