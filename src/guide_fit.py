# Kamera pinhole yang memetakan panel "pattern" 3D (pusat face) ke topeng panel hitam di gambar panduan. Keluaran: _tmp_cam2.npy
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
panel=np.load('_tmp_g2_panel.npy'); H,W=panel.shape
dt_out=distance_transform_edt(panel)  # jarak titik di dalam panel ke tepi (tak dipakai)
dt_to_panel=distance_transform_edt(~panel)
d=np.load('_tmp_patfaces.npz'); C=np.vstack([d[k+'c'] for k in ('L','R','FL','FR')]); N=np.vstack([d[k+'n'] for k in ('L','R','FL','FR')])
acc=np.load('_tmp_g2_acc.npy'); dt_acc=distance_transform_edt(~acc)
CA=np.vstack([d[k+'Ac'] for k in ('L','R','FL','FR')]); NA=np.vstack([d[k+'An'] for k in ('L','R','FL','FR')])
rs=np.random.RandomState(0); ia=rs.choice(len(CA),min(30000,len(CA)),replace=False); CA=CA[ia]; NA=NA[ia]
ya,xa=np.nonzero(acc); sa=rs.choice(len(ya),5000,replace=False); PA=np.stack([xa[sa],ya[sa]],1).astype(float)
idx=rs.choice(len(C),40000,replace=False); C=C[idx]; N=N[idx]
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
    uvA,qA,_=proj(CA,p); visA=((Cc-CA)*NA).sum(1)>0
    outA=(uvA[:,0]<0)|(uvA[:,0]>=W-1)|(uvA[:,1]<0)|(uvA[:,1]>=H-1); ucA=np.clip(uvA,0,[W-1.01,H-1.01])
    a2=np.minimum(map_coordinates(dt_acc,[ucA[:,1],ucA[:,0]],order=1),60); a2[outA]=60; a2[~visA]=0; a2=a2[::6]
    trA=cKDTree(uvA[visA]); b2=np.minimum(trA.query(PA)[0],60)
    return np.concatenate([a,b,3*a2,3*b2])
best=None
p0=np.load('_tmp_cam2.npy')
for fm,dz in ((1.0,0.0),(0.95,0.1),(1.05,-0.1)):
    q=p0.copy(); q[0]*=fm; q[5]+=dz
    r=least_squares(res,q,loss='soft_l1',f_scale=6,x_scale=[300,0.5,0.1,0.1,0.1,0.1,0.02],max_nfev=150)
    c=np.mean(res(r.x)); print(fm,dz,round(c,2),r.x.round(3),flush=True)
    if best is None or c<best[0]: best=(c,r.x)
print('BEST',best[0],list(best[1])); np.save('_tmp_cam2.npy',best[1])
