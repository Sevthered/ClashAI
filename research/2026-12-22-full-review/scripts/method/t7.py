from lib import *
# label noise from grid=floor: same lattice point, how often does floor give each of its cells
x=torch.tensor(Z['y_xy'][Z['y_gate']==1]); l=cell_label(x,'lattice'); f=cell_label(x,'floor'); 
def mir(x): y=x.clone(); y[:,0]=1-y[:,0]; return y
print('n',len(x),'floor label != lattice label %.3f'%(l!=f).float().mean(), 'after mirror %.3f'%(cell_label(mir(x),'lattice')!=cell_label(mir(x),'floor')).float().mean())
# entropy of floor cell given lattice point = irreducible CE added
import collections
for nme,ff in (('orig',f),('mirrored',cell_label(mir(x),'floor'))):
    ll=l if nme=='orig' else cell_label(mir(x),'lattice'); c=collections.defaultdict(collections.Counter)
    for a,q in zip(ll.tolist(),ff.tolist()): c[a][q]+=1
    H=sum(-k*np.log(k/sum(v.values())) for v in c.values() for k in v.values())/len(x); print(nme,'H(floor cell | lattice point) %.3f nats'%H)
