# Rapikan jaringan jahitan kursi: satu alur = satu garis (buang garis kembar sejajar), diluruskan, lalu kursi kiri = cermin kursi kanan.
# Masukan: src/stitch_fixed_R.npz (hasil stitch_fix.py) + _tmp_jbeads2.npz. Keluaran: src/stitch_R.npz, src/stitch_L.npz
import numpy as np, sys
sys.path.insert(0,'src')
import stitch_lines as sl, stitch_fix as sf
from scipy.spatial import cKDTree
MIRROR=0.0517
def dedupe(ch,D=0.02,MIN=0.04):
    ch=sorted(ch,key=sl.plen,reverse=True); kept=[]; pts=np.zeros((0,3)); out=[]
    for c in ch:
        dn=np.concatenate([np.linspace(c[i],c[i+1],max(2,int(np.linalg.norm(c[i+1]-c[i])/0.003)))[:-1] for i in range(len(c)-1)]+[c[-1:]])
        if len(pts):
            near=cKDTree(pts).query(dn)[0]<D
        else: near=np.zeros(len(dn),bool)
        i=0
        while i<len(dn):
            if near[i]: i+=1; continue
            j=i
            while j<len(dn) and not near[j]: j+=1
            r=dn[max(i-1,0):min(j+1,len(dn))]
            if sl.plen(r)>=MIN: out.append(r)
            i=j
        pts=np.vstack([pts,dn])
    return out
if __name__=='__main__':
    d=np.load('_tmp_jbeads2.npz'); co=d['Rco']; nm=d['Rnm']
    z=np.load('src/stitch_fixed_R.npz'); ch=[z[k] for k in z.files]
    ch=dedupe(ch); ch=sf.gap_links(ch,co,nm,MAXD=0.05,ANG=40)
    ch=[sl.finish(c,TOL=0.006) for c in ch if sl.plen(c)>=0.05]
    ch=[c for c in ch if sl.plen(c)>=0.06]
    print('R',len(ch),sum(sl.plen(c) for c in ch))
    np.savez('src/stitch_R.npz',**{f'c{i}':c for i,c in enumerate(ch)})
    L=[c*np.array([-1,1,1])+np.array([MIRROR,0,0]) for c in ch]
    np.savez('src/stitch_L.npz',**{f'c{i}':c for i,c in enumerate(L)})
