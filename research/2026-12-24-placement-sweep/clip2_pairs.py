import sys,time,multiprocessing as mp; sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sweep import Sim,S
c=lambda v:int((v+.5)*S)
FS=[(2,14),(3,14),(3,13)]
IG=[(0,4),(1,4),(2,4),(0,5),(0,6),(1,6),(1,7),(1,8),(2,8),(2,9),(5,8),(5,7),(5,6),(6,6),(7,6),(6,5),(6,4)]
W={}
def init(): W['s']=Sim('BattleRam',(3.5,17.5),['FireSpirits','IceGolemite'])
def job(a):
    fs,t=a; s=W['s']; out=[]                        # t = the earlier card's tick
    for d in range(-6,7):
        s.start(); full=s.hp(); s.e.step([],t)
        if d>=0: s.e.step([s.Cmd(0,0,c(fs[0]),c(fs[1]))],d)      # Fire Spirit first, Ice Golem d ticks later
        b=s.e.save_state()
        for ig in IG:
            s.e.load_state(b)
            if d<0:
                s.e.step([s.Cmd(0,1,c(ig[0]),c(ig[1]))],-d); s.e.step([s.Cmd(0,0,c(fs[0]),c(fs[1]))],0)
            else: s.e.step([s.Cmd(0,1,c(ig[0]),c(ig[1]))],0)
            hp,_=s.run(zero=True)
            if hp==full: out.append((t/20,d,fs,ig))
    return out
if __name__=='__main__':
    t0=time.time()
    with mp.Pool(11,init) as p: r=[x for y in p.imap_unordered(job,[(f,t) for f in FS for t in range(20,114)],chunksize=2) for x in y]
    print('sims',3*94*13*len(IG),'s',round(time.time()-t0),'full defences',len(r)); print(sorted(r)[:40])
