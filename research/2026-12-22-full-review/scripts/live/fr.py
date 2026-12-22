import glob,os,bisect
from PIL import Image,ImageDraw
D='/Users/sebastian/ClashAI/data/live_frames/'
_c={}
def near(a,t):
    if a not in _c: _c[a]=sorted(os.listdir(D+a))
    fs=_c[a]; k=f'f_{int(t*1000):012d}.jpg'; i=bisect.bisect_right(fs,k)-1
    return D+a+'/'+fs[max(i,0)]
def sheet(items,out,w=360,cols=5,crop=None):
    ims=[]
    for a,t,lab in items:
        p=near(a,t); im=Image.open(p).convert('RGB')
        if crop: im=im.crop(crop)
        im=im.resize((w,int(im.height*w/im.width)))
        d=ImageDraw.Draw(im); d.rectangle((0,0,w,14),fill=(0,0,0)); d.text((2,1),f'{lab} {os.path.basename(p)[2:-4]}',fill=(255,255,0)); ims.append(im)
    h=ims[0].height; rows=-(-len(ims)//cols)
    S=Image.new('RGB',(w*cols,h*rows))
    for i,im in enumerate(ims): S.paste(im,((i%cols)*w,(i//cols)*h))
    S.save(out)
