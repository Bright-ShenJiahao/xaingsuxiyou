import numpy as np
from PIL import Image
def mode_down(rgba,w,h,pal_img):
    """把高分辨率像素画按格子取众数缩小，不做颜色平均"""
    H0,W0=rgba.shape[:2]
    im=Image.fromarray(rgba.astype('uint8'))
    idx=np.asarray(im.convert('RGB').quantize(palette=pal_img,dither=Image.Dither.NONE))
    al=rgba[...,3]>0
    out_i=np.zeros((h,w),int);out_a=np.zeros((h,w),bool)
    sx=W0/w;sy=H0/h
    for y in range(h):
        y0=int(y*sy+sy*.2);y1=max(y0+1,int((y+1)*sy-sy*.2))
        for x in range(w):
            x0=int(x*sx+sx*.2);x1=max(x0+1,int((x+1)*sx-sx*.2))
            a=al[y0:y1,x0:x1]
            if a.mean()<0.5:continue
            v=idx[y0:y1,x0:x1][a]
            out_i[y,x]=np.bincount(v).argmax();out_a[y,x]=True
    pal=np.array(pal_img.getpalette()[:768]).reshape(-1,3)
    o=np.zeros((h,w,4),np.uint8);o[...,:3]=pal[out_i];o[...,3]=out_a*255
    return o
def outline(o,col=(10,18,20)):
    a=o[...,3]>0;n=np.zeros_like(a)
    for dy,dx in((1,0),(-1,0),(0,1),(0,-1)):n|=np.roll(np.roll(a,dy,0),dx,1)
    edge=n&~a;o=o.copy();o[edge,:3]=col;o[edge,3]=255;return o
