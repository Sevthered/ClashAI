"""Drive the real run_live on recorded frames with a fake clock and fake phone."""
import sys,os,bisect,types,json,argparse
sys.path.insert(0,'/Users/sebastian/ClashAI');sys.path.insert(0,sys.argv[0].rsplit('/',1)[0]); os.chdir('/Users/sebastian/ClashAI'); os.environ['ADB']='/usr/bin/true'
import numpy as np
from PIL import Image
import pipeline.live.agent as A, pipeline.live.capture as C, pipeline.live.scrcpy_link as SL, pipeline.live.foreground as F, pipeline.live.control as K
from pipeline.live.capture import Frame
D='/Users/sebastian/ClashAI/data/live_frames/'
class Clock:
    def __init__(s,t): s.t=t
    def monotonic(s): return s.t
    def time(s): return s.t
    def perf_counter(s): return s.t
    def sleep(s,d): s.t+=max(d,0.001)
_KC=K.Controller
class Done(Exception): pass
def run(a,t0,t1,edit=None,stale=None,extra=(),err_at=None,log='/dev/null'):
    ck=Clock(t0); fs=sorted(os.listdir(D+a)); ts=[int(f[2:-4])/1000 for f in fs]; cache={}
    taps=[]
    class Src:
        stream_size=(720,1280)
        def __init__(s,l): pass
        def start(s): return s
        def stop(s): pass
        def wait_newer(s,i,timeout=0): return s.latest()
        def latest(s):
            t=ck.t
            if t>t1: raise Done()
            if err_at and t>=err_at: raise RuntimeError('scrcpy frame reader failed')
            tt=t if stale is None or t<stale else stale
            i=max(0,bisect.bisect_right(ts,tt)-1)
            if i not in cache:
                cache.clear(); cache[i]=np.asarray(Image.open(D+a+'/'+fs[i]).convert('RGB'))
            im=cache[i]
            if edit: im=edit(t,im)
            return Frame(im,i+1,t,0,0.0)
    class Link:
        def __init__(s,**k): pass
        def __enter__(s): return s
        def __exit__(s,*e): pass
        def send(s,m): pass
    class FG:
        pkg=F.OFFICIAL_PKG
        def __init__(s,*x): pass
        def start(s): return s
        def official(s): return True
    C.FrameSource=Src; SL.ScrcpyLink=Link; F.ForegroundWatch=FG; A.time=ck
    class Ctl(_KC):
        def __init__(s,send,ss,p,w): super().__init__(send,ss,p,w,sleep=ck.sleep)
        def tap_frame(s,x,y):
            r=super().tap_frame(x,y); taps.append((round(ck.t,1),r)); return r
    K.Controller=Ctl
    ns=[]
    orig=A.run_live
    A_run=lambda: A.main(['--auto-queue','--matches',str(dict(extra).get('matches',8)),'--log',log])
    try: rc=A_run()
    except Done: rc='end of clip'
    except BaseException as e: rc=f'CRASH {type(e).__name__}: {e}'
    print('-> rc',rc,'at',round(ck.t,1)); return taps,rc
