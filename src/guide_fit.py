# Kamera pinhole yang memetakan panel "pattern" 3D (pusat face) ke topeng panel hitam di gambar panduan. Keluaran: _tmp_cam2.npy
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
panel=np.load('_tmp_g2_panel.npy'); H,W=panel.shape
dt_out=distance_transform_edt(panel)  # jarak titik di dalam panel ke tepi (tak dipakai)
dt_to_panel=distance_transform_edt(~panel)
d=np.load('_tmp_patfaces.npz'); C=np.vstack([d[k+'c'] for k in ('L','R','FL','FR')]); N=np.vstack([d[k+'n'] for k in ('L','R','FL','FR')])
rs=np.random.RandomState(0); idx=rs.choice(len(C),40000,replace=False); C=C[idx]; N=N[idx]
ys,xs=np.nonzero(panel); sel=rs.choice(len(ys),6000,replace=False); PX=np.stack([xs[sel],ys[sel]],1).astype(float)
def cam(p):
    f,D,th,tx,ty,tz,roll=p
    T=np.array([tx,ty,tz]); dirv=np.array([0,np.cos(th),-np.sin(th)]); Cc=T-D*dirv
    fw=dirv; up0=np.array([0,0,1.]); rt=np.cross(fw,up0); rt/=np.linalg.norm(rt); up=np.cross(rt,fw)
    cr,sr=np.cos(roll),np.sin(roll); rt2=cr*rt+sr*up; up2=-sr*rt+cr*up
    return Cc,np.stack([rt2,up2,fw])
def proj(X,p):
    Cc,B=cam(p); q=(X-Cc)@B.T; return np.stack([W/2+p[0]*q[:,0]/q[:,2],H/2-p[0]*q[:,1]/q[:,2]],1),q,Cc
def res(p):
    uv,q,Cc=proj(C,p)
    vis=((Cc-C)*N).sum(1)>0
    u=uv[vis]
    out=(uv[:,0]<0)|(uv[:,0]>=W-1)|(uv[:,1]<0)|(uv[:,1]>=H-1)
    uc=np.clip(uv,0,[W-1.01,H-1.01])
    a=map_coordinates(dt_to_panel,[uc[:,1],uc[:,0]],order=1); a=np.minimum(a,60); a[out]=60; a[~vis]=0
    a=a[::8]
    tr=cKDTree(u) if len(u)>10 else None
    b=np.minimum(tr.query(PX)[0],60) if tr is not None else np.full(len(PX),60.)
    return np.concatenate([a,b])
best=None
for th in (0.3,0.6,0.9,1.2):
  for f0 in (1500,3000):
    D=f0/ (1300/ 3.3)   # perkiraan jarak agar lebar ~ 3.3 m muat ~1300 px
    p0=np.array([f0,D,th,0.026,-1.7,1.4,0.0])
    r=least_squares(res,p0,loss='soft_l1',f_scale=6,x_scale=[300,0.5,0.1,0.1,0.1,0.1,0.02],max_nfev=200)
    c=np.mean(res(r.x)); print(th,f0,round(c,2),r.x.round(3),flush=True)
    if best is None or c<best[0]: best=(c,r.x)
print('BEST',best[0],list(best[1])); np.save('_tmp_cam2.npy',best[1])
