# Jahitan HANYA di sandaran, simetris: ambil setengah kiri jaringan (src/stitch_R.npz hasil stitch_tidy.py, diindeks manual dari plot berlabel), cerminkan ke kanan
# terhadap sumbu simetri sandaran x=0.696 (hasil fit, galat median ~3 mm). Dudukan tidak diberi jahitan (z<=1.05 dibuang). Legrest punya file sendiri.
# Pakai: python -I src/stitch_backrest.py <stitch_R_sumber.npz>  -> menimpa src/stitch_R.npz & src/stitch_L.npz
import numpy as np, sys
sys.path.insert(0,'src')
import stitch_lines as sl
XC=0.696; MIRROR=0.0517; ZMIN=1.06
KEEP_HALF=[6,20,9,40,89,38,37,33,101,51,41,78,110,48,3]   # setengah kiri (x<XC)
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'src/stitch_R.npz'); src=[z[k] for k in z.files]
def clip(c):
    out=[];cur=[]
    for p in c:
        if p[2]>ZMIN and 0.2<p[0]<=XC+0.0005: cur.append(p)
        else:
            if len(cur)>1: out.append(np.array(cur))
            cur=[]
    if len(cur)>1: out.append(np.array(cur))
    return out
mir=lambda c:c*np.array([-1,1,1])+np.array([2*XC,0,0])
ch=[]
for i in KEEP_HALF:
    for c in clip(src[i]):
        c=np.array(c); 
        ch+=[c,mir(c)[::-1]]
ch=[c for c in ch if sl.plen(c)>=0.05]
print('backrest chains',len(ch),round(sum(sl.plen(c) for c in ch),2))
np.savez('src/stitch_R.npz',**{f'c{i}':c for i,c in enumerate(ch)})
np.savez('src/stitch_L.npz',**{f'c{i}':c*np.array([-1,1,1])+np.array([MIRROR,0,0]) for i,c in enumerate(ch)})
