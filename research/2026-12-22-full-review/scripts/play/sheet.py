"""sheet.py run match t0 t1 [n=12] : contact sheet + decision text"""
import sys,glob,bisect,os
from PIL import Image,ImageDraw
from lib import *
run,n,t0,t1=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]);N=int(sys.argv[5]) if len(sys.argv)>5 else 12
m=next(m for m in pickle.load(open(P+"ag.pkl","rb")) if m["run"]==run and m["n"]==n)
R=[r for r in m["rows"] if t0-1<=r["reads"]["t_sec"]<=t1+1]
F=sorted(glob.glob(f"/Users/sebastian/ClashAI/data/live_frames/a{run[4:]}/f_*.jpg")); T=[int(f[-16:-4])/1000 for f in F]
import numpy as np
off=np.median([r["t_host"]-r["reads"]["t_sec"] for r in R])
W=236;ims=[]
for t in np.linspace(t0,t1,N):
    i=min(len(T)-1,bisect.bisect_left(T,t+off)); im=Image.open(F[i]).crop((0,130,720,1200)).resize((W,int(W*1070/720)))
    d=ImageDraw.Draw(im);d.rectangle((0,0,60,13),fill="black");d.text((2,1),"%.1f"%(T[i]-off),fill="yellow");ims.append(im)
cols=6;rows=(N+cols-1)//cols;S=Image.new("RGB",(cols*W,rows*ims[0].height))
for k,im in enumerate(ims): S.paste(im,((k%cols)*W,(k//cols)*ims[0].height))
S.save(P+f"s_{run}_{n}_{int(t0)}.jpg",quality=88)
for r in R:
    d=r["decision"];e=[(u[0],round(u[2],1),round(u[3],1)) for u in r["reads"]["units"] if u[1]==1];mine=[(u[0],round(u[2]),round(u[3])) for u in r["reads"]["units"] if u[1]==0]
    print("%.1f el%s p%.2f %-8s %s | HAND %s | E %s | ME %s"%(r["reads"]["t_sec"],r["reads"]["elixir"],d["p_gate"],d.get("why","")[:8]+("/"+d["rule"] if d.get("rule") else ""),("**%s(%.1f,%.1f)%s"%(d["card"],d["x"]*18,d["y"]*32,"" if r.get("accepted") else "UNCONF")) if d["play"] else "-",",".join((h or "?")[:7] for h in r["reads"]["hand"])," ".join("%s@%s,%s"%x for x in e)," ".join("%s@%s,%s"%x for x in mine)))
