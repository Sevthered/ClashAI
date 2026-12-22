from dl import *
row=lambda b,p:torow(pol,b,p); base=pickle.load(open(R+'lbase.pkl','rb'))
r=run(pol,[row(clock(x['bs']),x['past']) for x in L],al); cmp('B2 clock +1.3',base,r,al)
r=run(pol,[row(el(x['bs']),x['past']) for x in L],al); cmp('B3 my elixir +1.3 s regen',base,r,al)
r=run(pol,[row(op(x['bs']),x['past']) for x in L],al); cmp('B4 opp elixir +1.3 s regen',base,r,al)
r=run(pol,[row(x['bs'],pdt(x['past'])) for x in L],al); cmp('B5 past dt +1.3',base,r,al)