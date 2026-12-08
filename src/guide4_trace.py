# Garis jahitan ASLI (tiap garis tipis dari pasangan garis ganda, sudut tajam terjaga) langsung dari panduan-jahitan2.jpg resolusi penuh -> skeleton -> rantai (koordinat setengah-resolusi 1345x1808 seperti _tmp_g2_*.npy).
# Keluaran: _tmp_g4_chains.npz (+ _tmp_g4_ov.png). Jahitan silang (X) tetap dari src/guide3_filter.py.
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation,distance_transform_edt,convolve,label
from skimage.morphology import skeletonize
g=np.asarray(Image.open('panduan-jahitan2.jpg').convert('L'),float)
pan=np.load('_tmp_g2_panel.npy').astype(bool); acc=np.load('_tmp_g2_acc.npy').astype(bool)
up=lambda m: np.repeat(np.repeat(m,2,0),2,1)
pan2=binary_dilation(up(pan),iterations=14); dta=distance_transform_edt(~up(acc))
m=(g>125)&pan2&(dta>12)
# bagian atas sandaran (tepi panel) bukan garis jahitan
m[:880,:]=False
sk=skeletonize(m); print('skeleton px',sk.sum())
K=np.ones((3,3),int); K[1,1]=0
deg=convolve(sk.astype(int),K,mode='constant')*sk
ys,xs=np.nonzero(sk); pix=set(zip(ys.tolist(),xs.tolist()))
def nb(p):
    y,x=p; return [(y+dy,x+dx) for dy in (-1,0,1) for dx in (-1,0,1) if (dy or dx) and (y+dy,x+dx) in pix]
nodes={p for p in pix if deg[p]!=2}
seen=set(); chains=[]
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
    chains.append(walk(p,nb(p)[0]))
def plen(c): c=np.array(c,float); return np.linalg.norm(np.diff(c,axis=0),axis=1).sum()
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
dta_h=dta[::2,::2]
res=[]
for c in chains:
    free=deg[c[0]]==1 or deg[c[-1]]==1; L=plen(c)
    if L<(24 if free else 6): continue            # duri pendek / serpihan
    P=np.array(c,float)[:,::-1]                    # (x,y) resolusi penuh
    xi=np.clip((P[:,0]/2).astype(int),0,1344); yi=np.clip((P[:,1]/2).astype(int),0,1807)
    if (dta_h[yi,xi]<22).mean()>0.5: continue      # jahitan silang tepi aksen
    P=rdp(P,0.9)
    if len(P)>2:   # haluskan titik yang lurus-lengkung, sudut tajam (>35 derajat) tetap
        Q=P.copy()
        for i in range(1,len(P)-1):
            a=P[i]-P[i-1]; b=P[i+1]-P[i]; ang=np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9),-1,1)))
            if ang<35: Q[i]=0.25*P[i-1]+0.5*P[i]+0.25*P[i+1]
        P=Q
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; t=np.unique(np.r_[np.arange(0,d[-1],4.0),d[-1],d[:-1]])  # sampel rapat + semua titik sudut
    P=np.stack([np.interp(t,d,P[:,0]),np.interp(t,d,P[:,1])],1)
    # perpanjang ujung 2.5 px resolusi penuh agar sambungan antar rantai menutup
    for e,(a,b) in ((0,(P[0],P[1])),(-1,(P[-1],P[-2]))):
        v=a-b; n=np.linalg.norm(v)
        if n>1e-6: P=np.vstack([a+v/n*2.5,P]) if e==0 else np.vstack([P,a+v/n*2.5])
    res.append(P/2)
print(len(chains),'->',len(res),'px total',round(sum(plen(r) for r in res)))
np.savez('_tmp_g4_chains.npz',**{f'c{i}':r for i,r in enumerate(res)})
im=Image.open('panduan-jahitan2.jpg').convert('RGB').resize((1345,1808)); d=ImageDraw.Draw(im)
for r in res: d.line([tuple(p) for p in r],fill=(0,255,0),width=1)
im.crop((100,400,1300,1800)).save('_tmp_g4_ov.png')
