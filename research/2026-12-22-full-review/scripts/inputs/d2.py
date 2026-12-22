from d1 import *
row=lambda b,p:torow(pol,b,p); base=pickle.load(open(R+'lbase.pkl','rb'))
def full(i,pe=False):
    x=L[i]; bs=ownlead(i)
    if pe:
        b,_=pend(x); bs=rep(bs,units=bs.units+b.units[len(x['bs'].units):])
    return clock(op(el(bs)))
r=run(pol,[row(full(i),pdt(x['past'])) for i,x in enumerate(L)],al); cmp('B  whole sim look-ahead (B1-B5)',base,r,al)
r=run(pol,[row(full(i,True),pdt(x['past'])) for i,x in enumerate(L)],al); cmp('A+B',base,r,al)
P=[ownhold(i) for i in range(len(L))]; m=np.array([a for _,a in P]); print('own unit dropout held in',m.mean())
r=run(pol,[row(b,x['past']) for (b,_),x in zip(P,L)],al); cmp('C own units held up to 2 reads',base,r,al)
def opb(bs,d=1.5,t0=120): return rep(bs,opp_elixir=max(0,bs.opp_elixir-(d if bs.t_sec>t0 else 0)))
k=np.array([x['bs'].t_sec>120 for x in L]); f=lambda b,k:tuple(a[k] for a in b)
r=run(pol,[row(opb(x['bs']),x['past']) for x in L],al); cmp('D opp elixir -1.5 after 120 s',base,r,al); cmp('D   only t>120',f(base,k),f(r,k),al[k])
for d in (-1,1): r=run(pol,[row(clock(x['bs'],d),x['past']) for x in L],al); cmp(f'E clock {d:+d}s',base,r,al)
for d in (-.45,.45): r=run(pol,[row(rep(x['bs'],my_elixir=min(10,x['bs'].my_elixir+(d if x['bs'].my_elixir<10 else 0))),x['past']) for x in L],al); cmp(f'F my elixir {d:+.2f} (inside the shown pip)',base,r,al)
r=run(pol,[row(rep(x['bs'],opp_elixir=5.8),x['past']) for x in L],al); cmp('D2 opp elixir constant 5.8',base,r,al)
