# Perbaiki rantai g4 yang memotong sudut (garis lurus/chord): bagian yang menyimpang >3px dari garis putih panduan
# ditelusuri ulang menyusuri piksel putih (jalur biaya-terendah) antara dua titik baik di kiri-kanannya.
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt as E
from skimage.graph import route_through_array
P='C:/Users/LENOVO LOQ/Projects/alldila-jok-simulator/'
g=np.array(Image.open(P+'panduan-jahitan2.jpg').convert('RGB')).min(2)>170
d=E(~g)
cost=np.where(g,1.0,40.0)
def resamp(path,step):
    path=np.asarray(path,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    if s[-1]<1e-6: return path[:1]
    n=max(2,int(round(s[-1]/step))+1); t=np.linspace(0,s[-1],n)
    return np.c_[np.interp(t,s,path[:,0]),np.interp(t,s,path[:,1])]
def fix(c):               # c: full-res (x,y)
    xi=c[:,0].astype(int).clip(0,2689); yi=c[:,1].astype(int).clip(0,3615)
    v=d[yi,xi]; bad=v>3
    if not bad.any(): return c,False
    step=np.median(np.linalg.norm(np.diff(c,axis=0),axis=1))
    out=[];i=0;n=len(c);changed=False
    while i<n:
        if not bad[i]: out.append(c[i]); i+=1; continue
        j=i
        while j<n and bad[j]: j+=1
        if i==0 or j==n: out.extend(c[i:j]); i=j; continue
        a=c[i-1]; b=c[j]
        x0=int(min(a[0],b[0])-40); x1=int(max(a[0],b[0])+40); y0=int(min(a[1],b[1])-40); y1=int(max(a[1],b[1])+40)
        x0=max(x0,0);y0=max(y0,0);x1=min(x1,2690);y1=min(y1,3616)
        sub=cost[y0:y1,x0:x1]
        # titik awal/akhir ke piksel putih terdekat
        def sn(p):
            px=int(p[0])-x0; py=int(p[1])-y0; r=6
            w=g[y0:y1,x0:x1][max(py-r,0):py+r+1,max(px-r,0):px+r+1]
            ys,xs=np.nonzero(w)
            if len(xs)==0: return (py,px)
            k=np.argmin((xs+max(px-r,0)-px)**2+(ys+max(py-r,0)-py)**2); return (ys[k]+max(py-r,0),xs[k]+max(px-r,0))
        path,_=route_through_array(sub,sn(a),sn(b),fully_connected=True,geometric=True)
        path=np.array([(px+x0,py+y0) for py,px in path],float)
        if len(path)>16:   # haluskan kerutan piksel (jendela 15 piksel, ujung tetap)
            k=15; h=k//2; pp=np.pad(path,((h,h),(0,0)),mode='edge'); sm=np.stack([np.convolve(pp[:,i],np.ones(k)/k,mode='valid') for i in range(2)],1); sm[0]=path[0]; sm[-1]=path[-1]; path=sm
        out.extend(resamp(path,step)[1:-1] if len(path)>2 else []); changed=True; i=j
    return np.array(out),changed
import os
z=dict(np.load(P+'_tmp_g4f_chains.npz'))
if os.path.exists(P+'_tmp_g4x_chains.npz'): z.update(dict(np.load(P+'_tmp_g4x_chains.npz')))   # garis tambahan dari src/guide7_extra.py
o={}
for k in z:
    c=z[k]*2; c2,ch=fix(c)
    if ch:
        v=d[c2[:,1].astype(int).clip(0,3615),c2[:,0].astype(int).clip(0,2689)]
        print(k,len(c),'->',len(c2),'max dev',round(v.max(),1))
    o[k]=c2/2
np.savez(P+'_tmp_g4g_chains.npz',**o)
