# Jalur jahitan silang (X) utuh per sisi: rantai skeleton (_tmp_g3x_chains.npz) + kandidat X (_tmp_g5_x.npy) diikat jadi satu jalur menerus
# (route cost mengikuti titik-titik X & kontur jarak tetap dari list aksen). Keluaran: _tmp_g5r_chains.npz (+ overlay _tmp_g5r_ov.png)
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt,gaussian_filter1d
from skimage.graph import route_through_array
acc=np.load('_tmp_g2_acc.npy').astype(bool); dta=distance_transform_edt(~acc)
ch=np.load('_tmp_g3x_chains.npz'); cand=np.load('_tmp_g5_x.npy')
drop={'c3','c4','c5','c6','c7','c13','c14','c15','c16'}
seeds=[ch[k] for k in ch.files if k not in drop]
# tiap rantai besar (>=50 titik) = satu sisi; potongan kecil digabungkan ke sisi terdekat
big=[c for c in seeds if len(c)>=50]; small=[c for c in seeds if len(c)<50]
pools=[list(c) for c in big]; nseed=[]
for s in small:
    cs=np.mean(s,axis=0); j=int(np.argmin([np.min(np.linalg.norm(np.array(p)-cs,axis=1)) for p in pools]))
    if np.min(np.linalg.norm(np.array(pools[j])-cs,axis=1))<80: pools[j]+=list(s)
for j,p in enumerate(pools):
    P=np.array(p); d=np.min(np.linalg.norm(cand[:,None]-P[None,::3],axis=2),axis=1)
    C=cand[(d<40)&(cand[:,1]<1735)]
    # kandidat terpencil (tak ada tetangga X lain dalam 28 px) = noise, jangan jadi ujung jalur
    allp=np.vstack([P,C]); keep=[len(np.where(np.linalg.norm(allp-q,axis=1)<28)[0])>=3 for q in C]
    pools[j]=np.vstack([P,C[np.array(keep,bool)]]) if len(C) else P
    nseed.append(len(P))
H,W=dta.shape; out=[]
for P,ns in zip(pools,nseed):
    # ujung jalur = ujung rantai skeleton sendiri (bukan kandidat X liar di dalam list aksen)
    Ps=P[:ns]; D=np.linalg.norm(Ps[:,None]-Ps[None],axis=2); a,b=np.unravel_index(np.argmax(D),D.shape)
    x0,x1=int(P[:,0].min())-30,int(P[:,0].max())+30; y0,y1=int(P[:,1].min())-30,int(P[:,1].max())+30
    x0=max(x0,0); y0=max(y0,0); x1=min(x1,W); y1=min(y1,H)
    ys,xs=np.mgrid[y0:y1,x0:x1]; pm=np.zeros((y1-y0,x1-x0),bool)
    for q in P: pm[int(q[1])-y0,int(q[0])-x0]=True
    dp=distance_transform_edt(~pm); lvl=np.abs(dta[y0:y1,x0:x1]-np.median(dta[P[:,1].astype(int).clip(0,H-1),P[:,0].astype(int).clip(0,W-1)]))
    cost=1+0.25*np.minimum(dp,12)+0.15*np.minimum(lvl,10)
    path,_=route_through_array(cost,(int(P[a,1])-y0,int(P[a,0])-x0),(int(P[b,1])-y0,int(P[b,0])-x0),fully_connected=True,geometric=True)
    path=np.array(path,float)[:,::-1]+[x0,y0]
    path=np.stack([gaussian_filter1d(path[:,0],3,mode='nearest'),gaussian_filter1d(path[:,1],3,mode='nearest')],1)
    out.append(path)
np.savez('_tmp_g5r_chains.npz',**{f'c{i}':q for i,q in enumerate(out)})
print('jalur',len(out),[len(q) for q in out])
im=Image.open('panduan-jahitan2.jpg').convert('RGB').resize((1345,1808)); d=ImageDraw.Draw(im)
cols=[(255,0,0),(0,255,0),(0,160,255),(255,255,0),(255,0,255),(0,255,255),(255,128,0)]
for i,q in enumerate(out): d.line([tuple(p) for p in q],fill=cols[i%7],width=2)
im.crop((0,400,1345,1808)).save('_tmp_g5r_ov.png')
