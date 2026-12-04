# stitch_guide.npz (hasil guide_cast.py) -> src/stitch_L.npz, stitch_R.npz (sandaran+dudukan) dan stitch_legL.npz, stitch_legR.npz (legrest). Potong di lompatan 3D besar.
import numpy as np
g=np.load('src/stitch_guide.npz')
def split(c,J=0.035):
    j=np.nonzero(np.linalg.norm(np.diff(c,axis=0),axis=1)>J)[0]; out=[];s=0
    for k in list(j)+[len(c)-1]:
        if k+1-s>=4: out.append(c[s:k+1])
        s=k+1
    return out
def collect(prefix): return [x for k in g.files if k.startswith(prefix+'_') for x in split(g[k])]
for key,out in (('seatL','stitch_L'),('seatR','stitch_R'),('footL','stitch_legL'),('footR','stitch_legR')):
    ch=collect(key); print(key,len(ch),round(sum(np.linalg.norm(np.diff(c,axis=0),axis=1).sum() for c in ch),2))
    np.savez(f'src/{out}.npz',**{f'c{i}':c for i,c in enumerate(ch)})
