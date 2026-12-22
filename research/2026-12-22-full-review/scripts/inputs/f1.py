import pickle,numpy as np,sys,glob,os
sys.path.insert(0,'/Users/sebastian/ClashAI')
from PIL import Image,ImageDraw
R='/private/tmp/claude-502/-Users-sebastian-ClashAI/bcaf9121-4e9e-4474-bc6c-356b440d8a5d/scratchpad/rev_inputs/'
L=[x for x in pickle.load(open(R+'live.pkl','rb')) if x['tag']=='auto26']
fs=sorted(glob.glob('data/live_frames/a26/f_*.jpg')); ts=np.array([int(os.path.basename(f)[2:-4])/1000 for f in fs])
P=[x for x in L if x['rec']['decision'].get('play') and x['rec'].get('accepted') and x['rec']['decision']['card'] in('knight','tesla','skeletons') ]
out=[]
for c,pick in(('knight',(5,20)),('tesla',(8,)),('skeletons',(12,))):
    for k in pick:
        x=[p for p in P if p['rec']['decision']['card']==c][k]; t0=x['rec']['t_host']; cx,cy=x['rec']['cell_px']; row=[]
        for d in (.5,1,1.25,1.5,1.75,2,2.5,3):
            i=np.argmin(abs(ts-(t0+d))); im=Image.open(fs[i]).convert('RGB'); X=max(0,min(im.width-220,cx-110));Y=max(0,cy-150)
            cr=im.crop((X,Y,X+220,Y+220)); ImageDraw.Draw(cr).text((4,4),f'{c} +{ts[i]-t0:.2f}s',fill=(255,255,0)); row.append(cr)
        out.append(row)
W=Image.new('RGB',(220*8,220*len(out)))
for r,row in enumerate(out):
    for c,i in enumerate(row): W.paste(i,(220*c,220*r))
W.save(R+'land.png')
