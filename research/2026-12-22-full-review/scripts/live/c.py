import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from lib import *
M={(m['run'],m['n']):m for m in allm()}
def show(run,n,i,t0,t1):
    print('==',run,n,'tower',i)
    last=None
    for r in M[run,n]['recs']:
        t=r['reads']['t_sec']
        if t0<=t<=t1:
            k=(r['reads']['tower_hp'][i],None if r['tower_frac'][i] is None else round(r['tower_frac'][i],3))
            if k!=last: print('  %.1f host %.1f raw %s frac %s'%(t,r['t_host'],*k))
            last=k
show('auto24',2,3,60,170);show('auto24',4,3,80,115);show('auto24',9,2,20,40);show('auto25',9,2,30,52);show('auto26',5,5,235,256);show('auto26',5,2,235,256);show('auto26',6,2,150,200);show('auto26',8,4,150,168);show('auto24',9,5,120,140)
