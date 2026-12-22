import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from sim import *
from lib import load
R=[r for m in load('auto27') if m['n']==7 for r in m['recs']]
p=[r for r in R if r['decision']['play'] and 118<r['reads']['t_sec']<135][0]
print('stall at a play frame, t',p['reads']['t_sec'],p['decision']['card'],'logged enemy L frac',p['tower_frac'][4])
t=p['t_host']; taps,_=run('a27',t-8,t+60,stale=t); s=[x for x in taps if x[0]>t]; print('taps in the 60 s after the stall:',len(s),s[:4])
def popup(col,box,base=20):
    im=np.full((1280,720,3),base,np.uint8); x0,y0,x1,y1=box; im[y0:y1,x0:x1]=col; return im
for nm,col,box in (('yellow button at the Battle spot',(255,187,0),(250,960,470,1050)),('gold button at the Close spot',(255,191,88),(250,1040,470,1120)),('blue button at the Close spot',(78,175,255),(250,1040,470,1120)),('blue button low, x 250-470',(78,175,255),(250,1135,470,1200))):
    print('E:',nm); im=popup(col,box); taps,_=run('a27',29400,29420,edit=lambda t,i:im); print(len(taps),taps[:3])
