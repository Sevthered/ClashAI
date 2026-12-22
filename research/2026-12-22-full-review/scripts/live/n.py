import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *; from fr import *
M={(m['run'],m['n']):m for m in allm()}
S=sys.argv[1]
L={r['_line']:r for m in allm() for r in m['recs'] if m['run']=='auto24'}
def t(run,line): return [r for m in allm() if m['run']==run for r in m['recs'] if r['_line']==line][0]['t_host']
it=[]
for run,line in (('auto24',950),('auto24',952),('auto27',913)):
    h=t(run,line)
    for dt in (0,0.8,2.0,3.0): it.append(('a'+run[4:],h+dt,f'{line}+{dt}'))
sheet(it,S+'/s4.png',w=330,cols=4,crop=(0,60,720,1280))
