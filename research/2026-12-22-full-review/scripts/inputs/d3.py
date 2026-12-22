from dl import *
row=lambda b,p:torow(pol,b,p); base=pickle.load(open(R+'lbase.pkl','rb'))
def opb(bs,d=1.5,t0=120): return rep(bs,opp_elixir=max(0,bs.opp_elixir-(d if bs.t_sec>t0 else 0)))
k=np.array([x['bs'].t_sec>120 for x in L]); f=lambda b,k:tuple(a[k] for a in b)
r=run(pol,[row(opb(x['bs']),x['past']) for x in L],al); cmp('D opp elixir -1.5 after 120 s',base,r,al); cmp('D   only t>120',f(base,k),f(r,k),al[k])
for d in (-1,1): r=run(pol,[row(clock(x['bs'],d),x['past']) for x in L],al); cmp(f'E clock {d:+d}s',base,r,al)
for d in (-.45,.45): r=run(pol,[row(rep(x['bs'],my_elixir=min(10,x['bs'].my_elixir+(d if x['bs'].my_elixir<10 else 0))),x['past']) for x in L],al); cmp(f'F my elixir {d:+.2f} (inside the shown pip)',base,r,al)
r=run(pol,[row(rep(x['bs'],opp_elixir=5.8),x['past']) for x in L],al); cmp('D2 opp elixir constant 5.8',base,r,al)
