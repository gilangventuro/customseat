# Rapikan jaringan jahitan yang sudah ada (src/stitch_R.npz): buang garis kembar yang menempel/sejajar, serpihan pendek, kait ujung; luruskan; kursi kiri = cermin kanan.
# Pakai: python -I src/stitch_tidy.py   (membaca & menimpa src/stitch_R.npz, src/stitch_L.npz)
import numpy as np, sys
sys.path.insert(0,'src')
import stitch_lines as sl, stitch_clean as sc, stitch_fix as sf
from scipy.spatial import cKDTree
MIRROR=0.0517
z=np.load('src/stitch_R.npz'); ch=[z[k] for k in z.files]
n0=len(ch); l0=sum(sl.plen(c) for c in ch)
ch=sc.dedupe(ch,D=0.011,MIN=0.05)          # garis kembar rapat (<1.1 cm) dibuang; alur berbeda (lebih jauh) tetap
d=np.load('_tmp_jbeads2.npz'); ch=sf.gap_links(ch,d['Rco'],d['Rnm'],MAXD=0.05,ANG=40)   # sambung kembali ujung yang terputus akibat pembuangan garis kembar
ch=[sl.finish(c,TOL=0.0055) for c in ch if sl.plen(c)>=0.05]
ch=[c for c in ch if sl.plen(c)>=0.07]
print('R',n0,'->',len(ch),round(l0,2),'->',round(sum(sl.plen(c) for c in ch),2))
np.savez('src/stitch_R.npz',**{f'c{i}':c for i,c in enumerate(ch)})
np.savez('src/stitch_L.npz',**{f'c{i}':c*np.array([-1,1,1])+np.array([MIRROR,0,0]) for i,c in enumerate(ch)})
