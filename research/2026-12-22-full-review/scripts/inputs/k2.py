import pickle,numpy as np,sys,glob,os
sys.path.insert(0,'/Users/sebastian/ClashAI')
from PIL import Image,ImageDraw
R='/private/tmp/claude-502/-Users-sebastian-ClashAI/bcaf9121-4e9e-4474-bc6c-356b440d8a5d/scratchpad/rev_inputs/'
L=[x for x in pickle.load(open(R+'live.pkl','rb')) if x['tag']=='auto26']
fs=sorted(glob.glob('data/live_frames/a26/f_*.jpg')); ts=np.array([int(os.path.basename(f)[2:-4])/1000 for f in fs])
P=[x for x in L if x['rec']['decision'].get('play') and x['rec'].get('accepted') and x['rec']['decision']['card'] in('tesla','x_bow')]
P=[p for p in P if p['rec']['decision']['card']=='tesla' and round(p['rec']['decision']['x']*18)==9][1:4]+[p for p in P if p['rec']['decision']['card']=='tesla' and round(p['rec']['decision']['x']*18)==5][:2]+[p for p in P if p['rec']['decision']['card']=='x_bow'][:2]
W=Image.new('RGB',(260*len(P),260))
for n,x in enumerate(P):
    t0=x['rec']['t_host']; cx,cy=x['rec']['cell_px']; im=Image.open(fs[np.argmin(abs(ts-(t0+1.85)))]).convert('RGB'); d=ImageDraw.Draw(im); d.line((cx-14,cy,cx+14,cy),fill=(255,0,0),width=3); d.line((cx,cy-14,cx,cy+14),fill=(255,0,0),width=3)
    cr=im.crop((cx-130,cy-150,cx+130,cy+110)); ImageDraw.Draw(cr).text((4,4),f"{x['rec']['decision']['card']} x={x['rec']['decision']['x']*18:.1f} y={x['rec']['decision']['y']*32:.1f}",fill=(255,255,0)); W.paste(cr,(260*n,0))
W.save(R+'tesla.png')
