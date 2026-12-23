import sys,glob,collections,json,numpy as np
sys.path.insert(0,'.')
from pipeline.dataset import read_record
from pipeline.replay_truth import Truth,rows_down
from multiprocessing import Pool
def one(p):
    r=read_record(p); t=Truth(r)
    if not t.known: return ('unknown',str({k:bool(v) for k,v in r['expected']['tower_hp_by_side'].items()}),None,None)
    ff=t.first_false; f0=r['frames'][0]
    return ('ff<=200' if ff<=200 else 'ff<1200' if ff<1200 else 'ff<3600' if ff<3600 else 'later' if ff<1e9 else 'never', [ (x[0],x[1],x[5],x[6]) for x in f0['towers']] if ff<=200 else None, r['expected']['tower_hp_by_side'] if ff<=200 else None, r['levels']['towers'] if ff<=200 else None)
if __name__=='__main__':
    with Pool(2) as p: R=p.map(one,sorted(glob.glob('/tmp/trial/*.gz'))[::2],chunksize=8)
    print(collections.Counter(r[0] for r in R)); [print(r) for r in [x for x in R if x[0] in('ff<=200','unknown')][:3]]
    z=np.load('/tmp/trial.npz'); m=json.loads(str(z['meta'])); V=m['card_vocab']; t=z['tick']/20; play=z['y_gate']==1; d=rows_down(z['sc'],z['side']); al=z['sc'][:,64:70]>.5
    print('play rows by minute',[int((play&(t>=a)&(t<a+60)).sum()) for a in range(0,300,60)],'any tower down',int((play&d.any((1,2))).sum()),'enemy down',int((play&(~al[:,4:]).any(1)).sum()))
    br=play&np.isin(z['y_card'],[V.index(c) for c in('hog-rider','battle-ram','bandit','ram-rider')]); xy=z['y_xy']; ln=(xy[:,0]>=.5).astype(int); own=xy[:,1]>=15/32; a=np.zeros(3,int)
    for j in(0,1):
        q=br&~al[:,4+j]&al[:,5-j]; s=ln==j; a+=[(q&s&own).sum(),(q&~s&own).sum(),(q&s&~own).sum()]
    print('bridge cards, one enemy tower down: dead / live / pocket',a,(a/max(1,a.sum())).round(3))
    first={}
    for i in np.where(play)[0]:
        k=(z['rep'][i],z['side'][i]); 
        if k not in first or z['tick'][i]<z['tick'][first[k]]: first[k]=i
    i=np.array(list(first.values())); print('evo+hero cards in the first hand %.2f of %.2f decked'%((np.isin(z['hand_form'][i],(1,2))).sum(1).mean(),(np.isin(z['deck_form'][i],(1,2))).sum(1).mean()))
