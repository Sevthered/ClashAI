import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0]);sys.path.insert(0,'/Users/sebastian/ClashAI')
from fr import *; import numpy as np
from pipeline.live.perception import Perception
from pipeline.live.menus import *
from pipeline.live.agent import XBOW30_BAB
p=Perception(XBOW30_BAB)
def rng(a,t0,t1,step=1):
    fs=sorted(os.listdir(D+a)); return [f for f in fs if t0*1000<=int(f[2:-4])<=t1*1000][::step]
for a,t0,t1 in [('a27',28684,28700),('a24',7394,7405),('a27',29505,29518)]:
    print(a)
    for f in rng(a,t0,t1,2):
        im=np.asarray(Image.open(D+a+'/'+f).convert('RGB')); r=p.read(im,units=False)
        fz=r.in_battle and frozen_result(im,r.elixir)
        print(f[8:-4],'tmr',r.timer_text,'%.2f'%r.timer_conf,'IN_BATTLE' if r.in_battle else '-','FROZEN' if fz else '','el',r.elixir,r.hand if r.in_battle else '',[int(x) for x in r.ready],'screen',screen(im),'ok',ok_button(im) and round(ok_button(im)[0]*720))
