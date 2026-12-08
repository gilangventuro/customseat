# Deteksi tiap jahitan silang (X) langsung dari panduan-jahitan2.jpg (resolusi penuh): korelasi dua diagonal -> pusat X + arah garis tepi.
# Keluaran: _tmp_g5_x.npy  baris=(x,y) setengah-resolusi 1345x1808, + overlay _tmp_g5_ov.png
import numpy as np
from PIL import Image,ImageDraw
from scipy.signal import fftconvolve
from scipy.ndimage import distance_transform_edt,maximum_filter,binary_dilation
g=np.asarray(Image.open('panduan-jahitan2.jpg').convert('L'),float)
pan=np.load('_tmp_g2_panel.npy').astype(bool); acc=np.load('_tmp_g2_acc.npy').astype(bool)
up=lambda m: np.repeat(np.repeat(m,2,0),2,1)
accf=up(acc); panf=binary_dilation(up(pan),iterations=14); dta=distance_transform_edt(~accf)
m=((g>125)&panf&(dta>16)).astype(float); m[:880,:]=0
N=13; k1=np.eye(N); k2=np.fliplr(k1)
r1=fftconvolve(m,k1,mode='same'); r2=fftconvolve(m,k2,mode='same')
# bobot silang: dua diagonal harus sama-sama terisi, dan titik tengah sendiri putih
sc=np.minimum(r1,r2)*(m>0)
band=(dta<90)
cand=(sc>=7)&band&(sc==maximum_filter(sc,size=9))
ys,xs=np.nonzero(cand); print('kandidat',len(xs))
pts=np.stack([xs,ys],1).astype(float)/2
np.save('_tmp_g5_x.npy',pts)
im=Image.open('panduan-jahitan2.jpg').convert('RGB').resize((1345,1808)); d=ImageDraw.Draw(im)
for x,y in pts: d.ellipse([x-2,y-2,x+2,y+2],outline=(255,0,0))
im.crop((0,400,1345,1808)).save('_tmp_g5_ov.png')

# ---- rangkai pusat X menjadi rantai berurutan (diameter MST tiap gugus)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,minimum_spanning_tree,shortest_path
from scipy.spatial import cKDTree
pts=pts[pts[:,1]<1735]
T=cKDTree(pts); pr=T.query_pairs(13.0,output_type='ndarray')
A=coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(pts),)*2)
nc,lab=connected_components(A,directed=False)
chains=[]
for c in range(nc):
    idx=np.nonzero(lab==c)[0]
    if len(idx)<10: continue
    P=pts[idx]; D=np.linalg.norm(P[:,None]-P[None],axis=2); D[D>13]=0
    mst=minimum_spanning_tree(coo_matrix(D)).tocsr(); mst=mst+mst.T
    d0=shortest_path(mst,directed=False,indices=0,unweighted=False); a=int(np.argmax(np.where(np.isinf(d0),-1,d0)))
    da,pred=shortest_path(mst,directed=False,indices=a,return_predecessors=True); b=int(np.argmax(np.where(np.isinf(da),-1,da)))
    path=[b]
    while path[-1]!=a: path.append(pred[path[-1]])
    Q=P[path]
    if len(Q)<10: continue
    chains.append(Q)
print('rantai X',len(chains),[len(q) for q in chains])
np.savez('_tmp_g5_chains.npz',**{f'c{i}':q for i,q in enumerate(chains)})
im=Image.open('panduan-jahitan2.jpg').convert('RGB').resize((1345,1808)); d=ImageDraw.Draw(im)
cols=[(255,0,0),(0,255,0),(0,160,255),(255,255,0),(255,0,255),(0,255,255),(255,128,0)]
for i,q in enumerate(chains):
    d.line([tuple(p) for p in q],fill=cols[i%7],width=2); d.text(tuple(q[len(q)//2]+[6,0]),str(i),fill=(255,255,255))
im.crop((0,400,1345,1808)).save('_tmp_g5_ov2.png')
