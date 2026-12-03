# Perbaikan jaringan jahitan kursi: (1) rantai tambahan dari sisa manik yang belum tertutup, (2) tautan penutup celah antar-ujung rantai,
# (3) garis tarikan (trace) manual mengikuti pita manik untuk lengan puncak "^" di sandaran.
# Masukan: _tmp_jbeads2.npz (manik), src/stitch_base_{L,R}.npz (hasil src/stitch_lines.py). Keluaran: src/stitch_{L,R}.npz.
import numpy as np, sys
sys.path.insert(0,'src')
import stitch_lines as sl
from scipy.spatial import cKDTree
MIRROR=0.0685
def front_of(co,nm): return ((co[:,2]>1.05)&(nm[:,1]<-0.25))|((co[:,2]<=1.05)&((nm[:,2]>0.25)|(nm[:,1]<-0.25)))
def dense_of(ch,k=6):
    return np.concatenate([np.linspace(c[i],c[i+1],k)[:-1] for c in ch for i in range(len(c)-1)])
def extra(ch,co,nm,MIN=0.07):
    tr=cKDTree(dense_of(ch)); fr=front_of(co,nm); dist,_=tr.query(co); left=fr&(dist>0.009)
    P=sl.contract(co[left]); c2=sl.build(P,S=0.004,LINK=0.017,SPUR=0.05,MINLEN=0.05,CONN=0.0)
    out=[]
    for c in [x for c in c2 for x in sl.smooth(c)]:
        if sl.plen(c)<MIN: continue
        c=sl.finish(c); ok=tr.query(c)[0]>0.012; i=0
        while i<len(c):
            if not ok[i]: i+=1; continue
            j=i
            while j<len(c) and ok[j]: j+=1
            r=c[max(i-1,0):j+1]
            if sl.plen(r)>=MIN: out.append(r)
            i=j
    return out
def gap_links(ch,co,nm,MAXD=0.12,ANG=40,SUP=0.55,TOLB=0.007):
    tb=cKDTree(co[front_of(co,nm)]); pts=[];own=[]
    for k,c in enumerate(ch):
        for i in range(len(c)-1):
            q=np.linspace(c[i],c[i+1],4)[:-1]; pts.append(q); own+=[k]*len(q)
        pts.append(c[-1:]); own.append(k)
    pts=np.concatenate(pts); own=np.array(own); tp=cKDTree(pts); out=[c.copy() for c in ch]
    for k,c in enumerate(ch):
        for e in (0,-1):
            p=c[e]
            if any(own[i]!=k for i in tp.query_ball_point(p,0.004)): continue
            dv=p-c[min(len(c)-1,3)] if e==0 else p-c[max(0,len(c)-4)]; dv/=np.linalg.norm(dv)+1e-12; best=None
            for i in tp.query_ball_point(p,MAXD):
                if own[i]==k and np.linalg.norm(pts[i]-p)<0.1: continue
                v=pts[i]-p; L=np.linalg.norm(v)
                if L<0.012 or np.degrees(np.arccos(np.clip(np.dot(v/L,dv),-1,1)))>ANG: continue
                s=np.linspace(0,1,max(6,int(L/0.004)))[:,None]*v+p; sup=(tb.query(s)[0]<TOLB).mean()
                if sup<SUP: continue
                if best is None or L*(2-sup)<best[0]: best=(L*(2-sup),pts[i])
            if best: out[k]=np.vstack([best[1],out[k]]) if e==0 else np.vstack([out[k],best[1]])
    return out
def trace(P0,P1,co,nm,win=0.012,step=0.004):
    """garis dari P0 ke P1 yang menyesuaikan diri ke pita manik di sekitarnya (offset median per potongan, dihaluskan)"""
    fr=co[front_of(co,nm)]; tr=cKDTree(fr); P0=np.array(P0); P1=np.array(P1); L=np.linalg.norm(P1-P0); n=max(int(L/step),2)
    s=np.linspace(0,1,n+1)[:,None]*(P1-P0)+P0; u=(P1-P0)/L; out=[]
    for p in s:
        idx=tr.query_ball_point(p,win)
        if len(idx)<3: out.append(p); continue
        q=fr[idx]; off=q-p; off-=np.outer(off@u,u); out.append(p+np.median(off,axis=0))
    out=np.array(out); out[0]=P0; out[-1]=P1
    from scipy.ndimage import gaussian_filter1d
    sm=np.stack([gaussian_filter1d(out[:,k],3,mode='nearest') for k in range(3)],1); sm[0]=P0; sm[-1]=P1
    return sm
# lengan puncak "^" sandaran (kursi kanan): titik awal = pertemuan rantai di puncak, titik akhir = awal rantai di sisi kanan bawah (koordinat kursi kanan)
APEX_R=((0.6857,-0.5863,1.7413),(0.777,-0.595,1.677),'lengan')
if __name__=='__main__':
    d=np.load('_tmp_jbeads2.npz')
    for t in 'RL':
        co=d[t+'co']; nm=d[t+'nm']; z=np.load(f'src/stitch_base_{t}.npz'); ch=[z[k] for k in z.files]
        ch=ch+extra(ch,co,nm)
        a,b,_=APEX_R
        if t=='L': a=(MIRROR-a[0],a[1],a[2]); b=(MIRROR-b[0],b[1],b[2])
        ch.append(trace(a,b,co,nm))
        ch=gap_links(ch,co,nm)
        np.savez(f'src/stitch_{t}.npz',**{f'c{i}':c for i,c in enumerate(ch)}); print(t,len(ch),sum(sl.plen(c) for c in ch))
