import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0]);sys.path.insert(0,'/Users/sebastian/ClashAI')
from lib import *; from fr import *; import numpy as np
from collections import Counter
from pipeline.live.menus import *
for run in sys.argv[1:]:
    a='a'+run[4:]; c=Counter(); ex=[]
    iv=[(m['recs'][0]['t_host'],m['recs'][-1]['t_host']) for m in load(run) if m['recs']]
    for f in sorted(os.listdir(D+a))[::4]:
        t=int(f[2:-4])/1000
        if not any(x<=t<=y for x,y in iv): continue
        s=screen(np.asarray(Image.open(D+a+'/'+f).convert('RGB'))); c[s]+=1
        if s!='other': ex.append((f,s))
    print(run,c,ex[:12])
