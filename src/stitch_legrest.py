# Garis jahitan legrest: titik dasar alur (cekungan) -> kontraksi ke garis tengah alur -> rantai -> diluruskan (sama seperti kursi).
# Masukan: _tmp_lg1.npz (src/stitch_legrest_extract.py). Keluaran: src/stitch_legR.npz, src/stitch_legL.npz (garis tengah alur; baris ganda dibuat saat membuat benang).
import numpy as np, sys
sys.path.insert(0,'src')
import stitch_lines as sl
ZONE={'R':(0.435,0.978),'L':(0.0685-0.978,0.0685-0.435)}   # hanya area motif berlian di tengah (pinggir bolster tidak dijahit)
if __name__=='__main__':
    d=np.load('_tmp_lg1.npz'); sl.R=0.011
    for t in 'RL':
        co=d[t+'co']; nm=d[t+'nm']; dd=d[t+'d']; vm=d[t+'vm']; z0,z1=ZONE[t]
        sel=(dd<-0.0006)&(vm==1)&(nm[:,2]>0.2)&(co[:,0]>z0)&(co[:,0]<z1)
        P=sl.contract(co[sel],40); ch=sl.build(P,S=0.004,LINK=0.02,SPUR=0.075,MINLEN=0.08)
        # jaringan alur sudah tersambung di persimpangan: cukup haluskan & luruskan tiap rantai (tanpa menyambung/ membuang rantai pendek)
        sm=[x for c in ch for x in sl.smooth(c,sig=0.008)]; allc=[sl.finish(c) for c in sm if sl.plen(c)>=0.03]; allc=[c for c in allc if sl.plen(c)>=0.03]
        print(t,len(sel.nonzero()[0]),'rantai',len(allc),'panjang m',sum(sl.plen(c) for c in allc))
        np.savez(f'src/stitch_leg{t}.npz',**{f'c{i}':c for i,c in enumerate(allc)})
