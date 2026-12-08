# Rantai garis dari skeleton panduan-jahitan2.jpg (_tmp_g2_chains.npz, koordinat gambar 1345x1808) -> dua kelompok:
#  garis jahitan motif (_tmp_g3_chains.npz; termasuk lengkung tepi atas dudukan/legrest) dan jahitan silang (X) di tepi list aksen (_tmp_g3x_chains.npz; sisi yang tak terdeteksi dicerminkan dari kursi sebelah)
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
acc=np.load('_tmp_g2_acc.npy').astype(bool); pan=np.load('_tmp_g2_panel.npy').astype(bool)
dta=distance_transform_edt(~acc); dte=distance_transform_edt(pan)   # jarak ke aksen, jarak ke tepi panel (di dalam)
ch=np.load('_tmp_g2_chains.npz'); keep=[];xs=[]
for k in ch.files:
    c=ch[k]; xi=np.clip(c[:,0].astype(int),0,1344); yi=np.clip(c[:,1].astype(int),0,1807)
    fa=(dta[yi,xi]<22).mean(); fe=(dte[yi,xi]<9).mean()
    if fa>0.5: xs.append(c)
    elif fe>0.5:
        if c[:,1].mean()>900: keep.append(c)   # lengkung atas dudukan/legrest = jahitan asli; tepi atas sandaran bukan
    else: keep.append(c)
add=[]
allp=np.vstack(xs)
for c in xs:
    m=c.copy(); m[:,0]=1344-m[:,0]
    dd=np.array([np.min(np.linalg.norm(allp-p,axis=1)) for p in m[::4]])
    if np.median(dd)>25: add.append(m)
xs=xs+add
print('motif',len(keep),'silang',len(xs),'(cermin',len(add),')')
np.savez('_tmp_g3_chains.npz',**{f'c{i}':c for i,c in enumerate(keep)})
np.savez('_tmp_g3x_chains.npz',**{f'c{i}':c for i,c in enumerate(xs)})
im=Image.open('panduan-jahitan2.jpg').convert('RGB').resize((1345,1808)); d=ImageDraw.Draw(im)
for c in xs: d.line([tuple(p) for p in c],fill=(0,0,255),width=3)
for c in keep: d.line([tuple(p) for p in c],fill=(0,255,0),width=3)
im.crop((100,400,1300,1800)).resize((900,1050)).save('_tmp_g3_ov.png')
