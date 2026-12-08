# Garis tipis panduan yang hilang karena topeng panel/aksen di guide4_trace.py (segitiga & tepi atas dudukan kanan, tepi atas-kiri legrest kanan).
# Ditelusuri langsung dari panduan-jahitan2.jpg di kotak tertentu, dikurangi garis yang sudah ada (g4f) & jalur X. Keluaran: _tmp_g4x_chains.npz (setengah-resolusi)
import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening,binary_dilation,distance_transform_edt,convolve
from skimage.morphology import skeletonize
P='C:/Users/LENOVO LOQ/Projects/alldila-jok-simulator/'
g=np.asarray(Image.open(P+'panduan-jahitan2.jpg').convert('L'),float)
gw=g>125
thin=gw&~binary_opening(gw,np.ones((9,9),bool))
H,W=g.shape
cov=np.zeros((H,W),bool)
for f in ('_tmp_g4f_chains.npz','_tmp_g5r_chains.npz'):
    z=np.load(P+f)
    for k in z.files:
        c=(z[k]*2).astype(int); cov[c[:,1].clip(0,H-1),c[:,0].clip(0,W-1)]=True
dc=distance_transform_edt(~cov)
BOXES=[(1640,1855,1790,2080),(1710,2640,1830,2900)]
box=np.zeros((H,W),bool)
for x0,y0,x1,y1 in BOXES: box[y0:y1,x0:x1]=True
m=thin&box&(dc>9)
sk=skeletonize(binary_dilation(m,iterations=1))
K=np.ones((3,3),int); K[1,1]=0
deg=convolve(sk.astype(int),K,mode='constant')*sk
ys,xs=np.nonzero(sk); pix=set(zip(ys.tolist(),xs.tolist()))
def nb(p):
    y,x=p; return [(y+dy,x+dx) for dy in (-1,0,1) for dx in (-1,0,1) if (dy or dx) and (y+dy,x+dx) in pix]
nodes={p for p in pix if deg[p]!=2}; seen=set(); chains=[]
def walk(a,b):
    path=[a,b]; seen.add((a,b)); seen.add((b,a)); prev,cur=a,b
    while cur not in nodes:
        nx=[q for q in nb(cur) if q!=prev]
        if not nx: break
        nx.sort(key=lambda q:abs(q[0]-cur[0])+abs(q[1]-cur[1])); q=nx[0]
        if (cur,q) in seen: break
        seen.add((cur,q)); seen.add((q,cur)); path.append(q); prev,cur=cur,q
    return path
for s in sorted(nodes):
    for q in nb(s):
        if (s,q) not in seen: chains.append(walk(s,q))
for p in sorted(pix):
    if p in nodes or any((p,q) in seen for q in nb(p)): continue
    if nb(p): chains.append(walk(p,nb(p)[0]))
def plen(c): c=np.array(c,float); return np.linalg.norm(np.diff(c,axis=0),axis=1).sum()
def rdp(Pt,tol):
    keep=np.zeros(len(Pt),bool); keep[0]=keep[-1]=True; st=[(0,len(Pt)-1)]
    while st:
        a,b=st.pop()
        if b<=a+1: continue
        d=Pt[b]-Pt[a]; L=np.linalg.norm(d); q=Pt[a+1:b]-Pt[a]
        dev=np.linalg.norm(q,axis=1) if L<1e-9 else np.abs(q[:,0]*d[1]-q[:,1]*d[0])/L
        k=int(np.argmax(dev))
        if dev[k]>tol: keep[a+1+k]=True; st+=[(a,a+1+k),(a+1+k,b)]
    return Pt[keep]
res=[]
for c in chains:
    if plen(c)<6: continue
    Pt=rdp(np.array(c,float)[:,::-1],0.9)
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Pt,axis=0),axis=1))]
    if len(Pt)<2 or d[-1]<1: continue
    t=np.unique(np.r_[np.arange(0,d[-1],4.0),d[-1],d[:-1]])
    Pt=np.stack([np.interp(t,d,Pt[:,0]),np.interp(t,d,Pt[:,1])],1)
    res.append(Pt/2)
# dua garis diagonal ganda legrest kanan (1735..1772, 2748..2796): menyatu dengan garis tegak sehingga hilang di topeng tipis -> diambil per baris
for gi in (1,2):
    pts=[]
    for y in range(2750,2800,4):
        xs=np.where(gw[y,1722:1800])[0]+1722; gr=[];st=None
        for x in xs:
            if st is None or x-pp>1:
                if st is not None: gr.append((st+pp)/2)
                st=x
            pp=x
        if st is not None: gr.append((st+pp)/2)
        gr=[v for v in gr if v>1733.5]
        if len(gr)>=gi: pts.append((gr[gi-1],y))
    if len(pts)>=4: res.append(np.array(pts,float)/2)
print('rantai ekstra',len(res),[int(plen(r)*2) for r in res])
np.savez(P+'_tmp_g4x_chains.npz',**{f'e{i}':r for i,r in enumerate(res)})
