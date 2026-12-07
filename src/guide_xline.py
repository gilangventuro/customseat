# Garis jahitan silang (X) di tepi list aksen pada panduan-jahitan2.jpg: piksel putus-putus di pita sempit di sisi panel dari topeng aksen -> rantai 2D (_tmp_g2_xchains.npz)
import numpy as np
from PIL import Image
from scipy.ndimage import grey_opening,distance_transform_edt,gaussian_filter,binary_closing,label
from skimage.morphology import skeletonize
g=np.asarray(Image.open('panduan-jahitan2.jpg').convert('L'),float)
th=(g-grey_opening(g,size=(9,9)))>45
th=th.reshape(1808,2,1345,2).mean((1,3))
acc=np.load('_tmp_g2_acc.npy').astype(bool); pan=np.load('_tmp_g2_panel.npy').astype(bool)
dt=distance_transform_edt(~acc)
sk0=np.load('_tmp_g2_sk.npy').astype(bool)
from scipy.ndimage import binary_dilation
solid=binary_dilation(sk0,iterations=6)
roi=np.zeros_like(sk0); roi[430:1790,150:1260]=True
roi&=~((np.arange(1345)[None,:]>600)&(np.arange(1345)[None,:]<745))
d=(th>0.3)&~solid&roi&(dt<40)
m=gaussian_filter(d.astype(float),3)>0.12
m=binary_closing(m,iterations=2)
sk=skeletonize(m)
lab,n=label(sk,structure=np.ones((3,3)))
keep=np.zeros_like(sk)
for i in range(1,n+1):
    if (lab==i).sum()>=40: keep|=lab==i
np.save('_tmp_g2_xsk.npy',keep); print(n,keep.sum())
im=np.asarray(Image.open('_tmp_n2.png').convert('RGB')).copy(); im[keep]=(255,0,0)
Image.fromarray(im).crop((130,420,1300,1800)).save('_tmp_ov_x.png')
