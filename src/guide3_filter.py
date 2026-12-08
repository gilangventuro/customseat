# Rantai garis dari skeleton panduan-jahitan2.jpg (_tmp_g2_chains.npz, koordinat gambar 1345x1808) -> buang garis tepi list aksen (jahitan silang) & garis kontur panel; sisanya = garis jahitan motif. Keluaran: _tmp_g3_chains.npz (+ overlay _tmp_g3_ov.png)
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, binary_erosion
acc=np.load('_tmp_g2_acc.npy').astype(bool); pan=np.load('_tmp_g2_panel.npy').astype(bool)
dta=distance_transform_edt(~acc); dte=distance_transform_edt(pan)   # jarak ke aksen, jarak ke tepi panel (di dalam)
ch=np.load('_tmp_g2_chains.npz'); keep=[];drop=[]
for k in ch.files:
    c=ch[k]; xi=np.clip(c[:,0].astype(int),0,1344); yi=np.clip(c[:,1].astype(int),0,1807)
    fa=(dta[yi,xi]<22).mean(); fe=(dte[yi,xi]<9).mean()
    L=np.linalg.norm(np.diff(c,axis=0),axis=1).sum()
    (drop if (fa>0.5 or fe>0.5) else keep).append(c)
print('keep',len(keep),'drop',len(drop))
np.savez('_tmp_g3_chains.npz',**{f'c{i}':c for i,c in enumerate(keep)})
im=Image.open('panduan-jahitan2.jpg').convert('RGB').resize((1345,1808)); d=ImageDraw.Draw(im)
for c in drop: d.line([tuple(p) for p in c],fill=(255,0,0),width=3)
for c in keep: d.line([tuple(p) for p in c],fill=(0,255,0),width=3)
im.crop((100,400,1300,1800)).resize((900,1050)).save('_tmp_g3_ov.png')
