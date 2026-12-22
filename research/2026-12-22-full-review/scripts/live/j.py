import sys;sys.path.insert(0,sys.argv[0].rsplit('/',1)[0]);sys.path.insert(0,'/Users/sebastian/ClashAI')
from lib import *; from fr import *; import numpy as np
from pipeline.live.menus import *
run=sys.argv[1]; a='a'+run[4:]
iv=[(m['recs'][0]['t_host'],m['recs'][-1]['t_host']) for m in load(run) if m['recs']]
fs=sorted(os.listdir(D+a)); out=[];last=None
for f in fs:
    t=int(f[2:-4])/1000
    if any(x<=t<=y for x,y in iv): continue
    im=np.asarray(Image.open(D+a+'/'+f).convert('RGB')); s=screen(im)
    out.append((t,s))
import itertools
pickle=[(k,round(g[0][0],1),round(g[-1][0],1),len(g)) for k,g in ((k,list(g)) for k,g in itertools.groupby(out,key=lambda x:x[1]))]
print(run,len(out)); 
for p in pickle: print(*p)
