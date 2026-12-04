# Skeleton garis panduan (_tmp_g2_sk.npy) -> polyline 2D bersih (rantai antar simpul, pangkas duri pendek, RDP + haluskan). Keluaran: _tmp_g2_chains.npz
import numpy as np
from scipy.ndimage import convolve
sk=np.load('_tmp_g2_sk.npy').astype(bool); H,W=sk.shape
K=np.ones((3,3),int); K[1,1]=0
deg=convolve(sk.astype(int),K,mode='constant')*sk
ys,xs=np.nonzero(sk); pix=set(zip(ys.tolist(),xs.tolist()))
def nb(p):
    y,x=p; return [(y+dy,x+dx) for dy in (-1,0,1) for dx in (-1,0,1) if (dy or dx) and (y+dy,x+dx) in pix]
# dua piksel simpul bersebelahan -> gabung sebagai simpul
nodes={p for p in pix if deg[p]!=2}
seen=set(); chains=[]
def walk(a,b):
    path=[a,b]; seen.add((a,b)); seen.add((b,a)); prev,cur=a,b
    while cur not in nodes:
        nx=[q for q in nb(cur) if q!=prev and q not in nodes or (q in nodes and q!=prev)]
        nx=[q for q in nb(cur) if q!=prev]
        if not nx: break
        # pilih tetangga terdekat (4-konektif lebih dulu)
        nx.sort(key=lambda q:abs(q[0]-cur[0])+abs(q[1]-cur[1]))
        q=nx[0]
        if (cur,q) in seen: break
        seen.add((cur,q)); seen.add((q,cur)); path.append(q); prev,cur=cur,q
    return path
for s in sorted(nodes):
    for q in nb(s):
        if (s,q) in seen: continue
        chains.append(walk(s,q))
# lingkaran murni
for p in sorted(pix):
    if p in nodes or any((p,q) in seen for q in nb(p)): continue
    q=nb(p)[0]; chains.append(walk(p,q))
def plen(c): c=np.array(c,float); return np.linalg.norm(np.diff(c,axis=0),axis=1).sum()
# pangkas duri: rantai dengan ujung bebas (deg 1) lebih pendek dari 14 px yang menempel pada simpul
out=[]
for c in chains:
    free=deg[c[0]]==1 or deg[c[-1]]==1
    if plen(c)<(14 if free else 5): continue
    out.append(np.array(c,float)[:,::-1])  # (x,y)
def rdp(P,tol):
    keep=np.zeros(len(P),bool); keep[0]=keep[-1]=True; st=[(0,len(P)-1)]
    while st:
        a,b=st.pop()
        if b<=a+1: continue
        d=P[b]-P[a]; L=np.linalg.norm(d); q=P[a+1:b]-P[a]
        dev=np.linalg.norm(q,axis=1) if L<1e-9 else np.abs(q[:,0]*d[1]-q[:,1]*d[0])/L
        k=int(np.argmax(dev))
        if dev[k]>tol: keep[a+1+k]=True; st+=[(a,a+1+k),(a+1+k,b)]
    return P[keep]
def chaikin(P,it=2):
    for _ in range(it):
        Q=[P[0]]
        for i in range(len(P)-1): Q+=[0.75*P[i]+0.25*P[i+1],0.25*P[i]+0.75*P[i+1]]
        Q.append(P[-1]); P=np.array(Q)
    return P
res=[]
for c in out:
    P=rdp(c,1.2)
    P=chaikin(P,3) if len(P)>2 else P
    # resample tiap ~3 px
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; t=np.arange(0,d[-1],3.0); t=np.r_[t,d[-1]]
    res.append(np.stack([np.interp(t,d,P[:,0]),np.interp(t,d,P[:,1])],1))
print(len(chains),'->',len(res),'total px',round(sum(plen(r) for r in res)))
np.savez('_tmp_g2_chains.npz',**{f'c{i}':r for i,r in enumerate(res)})
from PIL import Image, ImageDraw
im=Image.open('panduan-jahitan.jpg').convert('RGB'); dr=ImageDraw.Draw(im)
import colorsys
for i,r in enumerate(res): dr.line([tuple(p) for p in r],fill=tuple(int(255*v) for v in colorsys.hsv_to_rgb((i*0.37)%1,1,1)),width=3)
im.save('_tmp_g2_chains.png')
