import numpy as np
import sys;sys.path.insert(0,'/tmp');from pix import mode_down,outline
from PIL import Image
U='/mnt/user-data/uploads/'
SRC=[('idle','1be10949',6),('run','36b2fae4',8),('jump','6b837a2a',(0,3)),('fall','6b837a2a',(3,6)),('dash','a6159f55',4),
('atk1','c7be017f',5),('atk2','d068843b',5),('atk3','bd5567af',7),('airatk','f4f5c1f1',5),('rise','99e987e0',5),('wave','8df5deef',5),
('heal','4858b41b',6),('hurt','74538ea0',3),('dead','c4facc88',6)]
NF={'6b837a2a':6}
FW,FH,BODY=80,56,44
def load(h,cyan=False):
    a=np.asarray(Image.open(U+h+'-image.webp').convert('RGBA')).astype(int)
    mx=a[...,:3].max(-1);mn=a[...,:3].min(-1)
    a[(mn>200)&(mx-mn<30),3]=0
    if cyan:
        r,g,b=a[...,0],a[...,1],a[...,2];a[(b>170)&(g>150)&(r<g-35),3]=0
    return a
def split(a,n):
    on=(a[...,3]>0).sum(0)>3;segs=[];s=None
    for x,v in enumerate(on):
        if v and s is None:s=x
        if not v and s is not None:
            if x-s>15:segs.append([s,x])
            s=None
    if s is not None:segs.append([s,len(on)])
    m=[]
    for g in segs:
        if m and g[0]-m[-1][1]<14:m[-1][1]=g[1]
        else:m.append(g)
    if len(m)!=n:
        w=a.shape[1]/n;m=[[int(i*w),int((i+1)*w)] for i in range(n)]
    return [a[:,x0:x1] for x0,x1 in m]
def hatw(f):
    r,g,b,al=f[...,0],f[...,1],f[...,2],f[...,3]
    hm=(al>0)&(r>150)&(g>115)&(b<130)&(r-b>55)&(abs(r-g)<70)
    return hm.sum(1).max()
cache={}
_pi=Image.open(U+'1be10949-image.webp').convert('RGB');PAL=_pi.resize((_pi.width//6,_pi.height//6),Image.NEAREST).quantize(40,method=Image.MEDIANCUT)
def frames_of(h):
    if h not in cache:
        n=NF.get(h) or [x[2] for x in SRC if x[1]==h][0]
        cache[h]=split(load(h,cyan=(h=='8df5deef')),n)
    return cache[h]
# reference: idle body height -> scale; hat width target
idle=frames_of('1be10949')
def bbox(f):
    ys,xs=np.where(f[...,3]>0);return ys.min(),ys.max(),xs.min(),xs.max()
idle_h=np.median([bbox(f)[1]-bbox(f)[0] for f in idle])
k_idle=BODY/idle_h
HAT=np.median([hatw(f) for f in idle])*k_idle
print('target hat px',HAT)
def cell(f,k):
    ys,xs=np.where(f[...,3]>0);f=f[ys.min():ys.max()+1,xs.min():xs.max()+1]
    w=max(1,round(f.shape[1]*k));h=max(1,round(f.shape[0]*k))
    s=outline(mode_down(f,w,h,PAL))
    r,g,b=s[...,0].astype(int),s[...,1].astype(int),s[...,2].astype(int)
    body=(s[...,3]>0)&(g>r+12)&(b>r+5)&(g<150)
    yy,xx=np.where(body) if body.sum()>5 else np.where(s[...,3]>0)
    cx=int(np.median(xx))
    solid=(s[...,3]>0)&~((np.minimum(np.minimum(r,g),b)>165))
    fy=np.where(solid.any(1))[0].max()
    c=Image.new('RGBA',(FW,FH));ox=FW//2-cx;oy=FH-1-fy
    c.alpha_composite(Image.fromarray(s),(0,0)) if False else c.paste(Image.fromarray(s),(ox,oy),Image.fromarray(s))
    return c
def bodyh(f):
    r,g,b,al=f[...,0],f[...,1],f[...,2],f[...,3]
    light=(np.minimum(np.minimum(r,g),b)>160)|((b>170)&(g>150)&(r<g-35))
    m=(al>0)&~light
    ys=np.where(m.sum(1)>2)[0]
    return ys.max()-ys.min()
UP={'idle':1.0,'run':0.97,'heal':1.0,'atk1':0.93,'atk2':0.95,'atk3':1.0,'wave':0.93,'hurt':0.97}
rows=[];K={}
for name,h,n in SRC:
    fr=frames_of(h)
    if isinstance(n,tuple):fr=fr[n[0]:n[1]]
    if name in UP:
        k=BODY*UP[name]/max(bodyh(f) for f in fr)
    else:
        hw=np.median([hatw(f) for f in frames_of(h) if hatw(f)>10]);k=HAT/hw*(0.92 if name=='dead' else 1)
    K[name]=k;rows.append((name,[cell(f,k) for f in fr]))
# calibrate hat-based rows against idle: hat width in idle at final scale
for name,(nm,fr) in zip([r[0] for r in rows],rows):pass
print({k:round(v,4) for k,v in K.items()})
n=max(len(r[1]) for r in rows)
sheet=Image.new('RGBA',(n*FW,len(rows)*FH))
for i,(nm,fr) in enumerate(rows):
    for j,c in enumerate(fr):sheet.alpha_composite(c,(j*FW,i*FH))
sheet.save('shen_jin_px.png')
bg=Image.new('RGBA',sheet.size,(15,26,28,255));bg.alpha_composite(sheet)
bg.save('shen_jin_px_prev.png');print(sheet.size)
