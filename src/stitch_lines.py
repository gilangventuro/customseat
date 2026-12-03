# Garis jahitan bersih dari manik benang pada tekstur: titik manik 3D -> kontraksi -> graf -> pangkas cabang pendek -> rantai -> haluskan.
# Masukan: _tmp_jbeads.npz (L,R: titik 3D manik). Keluaran: _tmp_jlines_<L|R>.npz (daftar polyline).
import numpy as np, sys
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from scipy.ndimage import gaussian_filter1d
R=0.009; K=40
def contract(P,it=40):
    P=P.copy()
    for _ in range(it):
        tr=cKDTree(P); dd,ix=tr.query(P,k=K); m=dd<=R
        nb=P[ix]; cnt=m.sum(1,keepdims=True); mean=(nb*m[...,None]).sum(1)/np.maximum(cnt,1)
        c=nb-mean[:,None,:]; C=np.einsum('nki,nkj,nk->nij',c,c,m.astype(float))
        ev,evec=np.linalg.eigh(C); e1=evec[:,:,2]
        dl=mean-P; dl=dl-(dl*e1).sum(1,keepdims=True)*e1
        P=P+0.6*dl
    return P
def build(P,S=0.004,LINK=0.017,SPUR=0.075,MINLEN=0.06,CONN=0.04):
    g=np.floor(P/S).astype(np.int64); _,inv=np.unique(g,axis=0,return_inverse=True); inv=inv.ravel(); nn=inv.max()+1
    N=np.zeros((nn,3)); np.add.at(N,inv,P); N/=np.bincount(inv)[:,None]
    tr=cKDTree(N); pr=np.array(sorted(tr.query_pairs(LINK)))
    w=np.linalg.norm(N[pr[:,0]]-N[pr[:,1]],axis=1)+1e-6
    A=coo_matrix((w,(pr[:,0],pr[:,1])),shape=(nn,nn)).tocsr()
    T=minimum_spanning_tree(A).tocoo(); ed=set((min(a,b),max(a,b)) for a,b in zip(T.row,T.col))
    adj=[set() for _ in range(nn)]
    for a,b in ed: adj[a].add(b); adj[b].add(a)
    L=lambda a,b:np.linalg.norm(N[a]-N[b])
    # pangkas cabang pendek (ujung -> persimpangan) berulang
    for _ in range(4):
        ch=False
        for s in [i for i in range(nn) if len(adj[i])==1]:
            if len(adj[s])!=1: continue
            path=[s]; tot=0; cur=s; prev=-1
            while True:
                nx=[q for q in adj[cur] if q!=prev]
                if len(nx)!=1: break
                tot+=L(cur,nx[0]); prev,cur=cur,nx[0]; path.append(cur)
                if len(adj[cur])>2: break
            if len(adj[cur])>2 and tot<SPUR:
                for p_ in path[:-1]:
                    for q in list(adj[p_]): adj[q].discard(p_)
                    adj[p_]=set()
                ch=True
        if not ch: break
    # rantai antar simpul derajat!=2
    seen=set(); chains=[]
    deg=lambda i:len(adj[i])
    for s in range(nn):
        if deg(s)==0 or deg(s)==2: continue
        for q in adj[s]:
            if (s,q) in seen: continue
            path=[s,q]; seen.add((s,q)); seen.add((q,s)); prev,cur=s,q
            while deg(cur)==2:
                nx=[z for z in adj[cur] if z!=prev][0]; seen.add((cur,nx)); seen.add((nx,cur)); path.append(nx); prev,cur=cur,nx
            if deg(s)>=3 and deg(cur)>=3 and sum(L(a,b) for a,b in zip(path[:-1],path[1:]))<CONN: continue   # penghubung pendek antar dua garis sejajar dibuang
            chains.append(path)
    for s in range(nn):   # lingkaran murni
        if deg(s)==2 and not any((s,q) in seen for q in adj[s]):
            path=[s]; prev=-1; cur=s
            while True:
                nx=[z for z in adj[cur] if z!=prev]; nx=nx[0] if prev!=-1 else nx[0]
                seen.add((cur,nx)); seen.add((nx,cur))
                if nx==s: path.append(s); break
                path.append(nx); prev,cur=cur,nx
            chains.append(path)
    # komponen terlalu pendek dibuang
    comp=np.zeros(nn,int)-1; rows=[];cols=[]
    for a in range(nn):
        for b in adj[a]: rows.append(a); cols.append(b)
    nc,cl=connected_components(coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(nn,nn)),directed=False)
    clen=np.zeros(nc)
    for ch_ in chains:
        for a,b in zip(ch_[:-1],ch_[1:]): clen[cl[a]]+=L(a,b)
    out=[]
    for ch_ in chains:
        if clen[cl[ch_[0]]]<MINLEN: continue
        out.append(N[ch_])
    return out
def _sm_seg(q,step,sig):
    n=len(q)
    if n<5: return q
    pad=min(n-1,int(3*sig/step)+1)
    lo=2*q[0]-q[1:pad+1][::-1]; hi=2*q[-1]-q[-pad-1:-1][::-1]
    e=np.vstack([lo,q,hi]); s=sig/step
    o=np.stack([gaussian_filter1d(e[:,k],s,mode='nearest') for k in range(3)],1)[pad:pad+n]
    o[0]=q[0]; o[-1]=q[-1]; return o
def smooth(pl,step=0.0015,sig=0.014,ANG=38,WIN=0.016):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pl,axis=0),axis=1))]
    if d[-1]<0.01: return [pl]
    t=np.arange(0,d[-1],step); q=np.stack([np.interp(t,d,pl[:,k]) for k in range(3)],1)
    w=int(WIN/step); n=len(q); cut=[0]
    if n>3*w:
        qs=_sm_seg(q,step,0.006)
        a=qs[w:-w]-qs[:-2*w]; b=qs[2*w:]-qs[w:-w]   # arah sebelum/sesudah
        cs=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-12)
        ang=np.degrees(np.arccos(np.clip(cs,-1,1)))
        i=0
        while i<len(ang):
            if ang[i]>ANG:
                j=i
                while j<len(ang) and ang[j]>ANG: j+=1
                k=i+int(np.argmax(ang[i:j]))+w
                if k-cut[-1]>2*w: cut.append(k)
                i=j
            else: i+=1
    cut.append(n-1)
    return [_sm_seg(q[c0:c1+1],step,sig) for c0,c1 in zip(cut[:-1],cut[1:])]
def straighten(c,RMS=0.0075,MAXD=0.016,MINL=0.04):
    # potongan yang hampir lurus (sisa goyangan scan) diganti garis lurus hasil kuadrat terkecil; ujung tetap pada proyeksi ujung lama
    if len(c)<6 or plen(c)<MINL: return c
    m=c.mean(0); u,sv,vt=np.linalg.svd(c-m,full_matrices=False); d=vt[0]
    dev=np.linalg.norm((c-m)-np.outer((c-m)@d,d),axis=1)
    if np.sqrt((dev**2).mean())>RMS or dev.max()>MAXD: return c
    t0=(c[0]-m)@d; t1=(c[-1]-m)@d; n=max(2,int(abs(t1-t0)/0.0015))
    return np.array([m+d*(t0+(t1-t0)*k/n) for k in range(n+1)])
def plen(c): return float(np.linalg.norm(np.diff(c,axis=0),axis=1).sum())
def bridge(chains,GAP=0.07,ANG=28):
    # sambung ujung-ujung rantai yang hampir sejajar & berdekatan (manik di scan kadang putus-putus)
    ends=[]
    for ci,c in enumerate(chains):
        if len(c)<8: continue
        for e in (0,1):
            p=c[0] if e==0 else c[-1]; q=c[min(10,len(c)-1)] if e==0 else c[max(-11,-len(c))]
            t=p-q; t/=np.linalg.norm(t)+1e-12; ends.append((ci,e,p,t))
    used=set(); out=[]
    cand=[]
    for a in range(len(ends)):
        for b in range(a+1,len(ends)):
            ca,ea,pa,ta=ends[a]; cb,eb,pb,tb=ends[b]
            if ca==cb: continue
            v=pb-pa; L=np.linalg.norm(v)
            if L>GAP or L<1e-4: continue
            v/=L
            aa=np.degrees(np.arccos(np.clip(np.dot(ta,v),-1,1))); ab=np.degrees(np.arccos(np.clip(np.dot(tb,-v),-1,1)))
            if aa<ANG and ab<ANG: cand.append((L+0.002*(aa+ab),a,b))
    for _,a,b in sorted(cand):
        if a in used or b in used: continue
        used.add(a); used.add(b)
        pa=ends[a][2]; pb=ends[b][2]; n=max(2,int(np.linalg.norm(pb-pa)/0.0015))
        out.append(np.array([pa+(pb-pa)*k/n for k in range(n+1)]))
    return out
def join(chains,TOL=1e-5):
    # sambung rantai yang ujungnya berhimpit (hasil bridge) menjadi satu garis panjang; hanya pada ujung yang berpasangan tunggal
    ends={}
    for i,c in enumerate(chains):
        for e,p in ((0,c[0]),(1,c[-1])): ends.setdefault(tuple(np.round(p/TOL).astype(np.int64)),[]).append((i,e))
    nxt={}
    for k,v in ends.items():
        if len(v)==2 and v[0][0]!=v[1][0]: nxt[v[0]]=v[1]; nxt[v[1]]=v[0]
    used=set(); out=[]
    for i,c in enumerate(chains):
        if i in used: continue
        # mundur ke awal rantai gabungan
        cur,fe=i,0; seen={i}
        while (cur,fe) in nxt and nxt[(cur,fe)][0] not in seen:
            j,e=nxt[(cur,fe)]; seen.add(j); cur,fe=j,1-e
        # maju dari awal
        path=[]; cur_i,ent=cur,fe
        while True:
            used.add(cur_i); seg=chains[cur_i] if ent==0 else chains[cur_i][::-1]; path.append(seg)
            ex=1-ent
            if (cur_i,ex) in nxt and nxt[(cur_i,ex)][0] not in used: cur_i,ent=nxt[(cur_i,ex)]
            else: break
        out.append(np.vstack([path[0]]+[q[1:] for q in path[1:]]))
    return out
def _rdp(P,tol):
    keep=np.zeros(len(P),bool); keep[0]=keep[-1]=True; st=[(0,len(P)-1)]
    while st:
        a,b=st.pop()
        if b<=a+1: continue
        d=P[b]-P[a]; L=np.linalg.norm(d)
        q=P[a+1:b]-P[a]
        dev=np.linalg.norm(q,axis=1) if L<1e-9 else np.linalg.norm(q-np.outer(q@d/L**2,d),axis=1)
        k=int(np.argmax(dev))
        if dev[k]>tol: keep[a+1+k]=True; st+=[(a,a+1+k),(a+1+k,b)]
    return P[keep]
def finish(c,TOL=0.005,SHARP=32,STEP=0.0015):
    # garis lurus: sederhanakan (RDP) lalu bulatkan sudut landai (Chaikin) tapi pertahankan sudut tajam motif
    if len(c)<4: return c
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
    if d[-1]<0.02: return c
    P=_rdp(c,TOL)
    for _ in range(2):   # kait kecil di ujung (segmen ujung pendek yang menekuk tajam) dibuang
        if len(P)>=4:
            for end in (0,1):
                Q=P if end==0 else P[::-1]
                s0=np.linalg.norm(Q[1]-Q[0]); a=Q[1]-Q[0]; b=Q[2]-Q[1]
                ang=np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12),-1,1)))
                if s0<0.03 and ang>40: Q=Q[1:]; P=Q if end==0 else Q[::-1]
    for _ in range(3):
        if len(P)<3: break
        a=P[1:-1]-P[:-2]; b=P[2:]-P[1:-1]
        cs=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-12); ang=np.degrees(np.arccos(np.clip(cs,-1,1)))
        Q=[P[0]]
        for i in range(1,len(P)-1):
            if ang[i-1]>=SHARP: Q.append(P[i])
            else: Q+=[0.75*P[i]+0.25*P[i-1],0.75*P[i]+0.25*P[i+1]]
        Q.append(P[-1]); P=np.array(Q)
    seg=np.linalg.norm(np.diff(P,axis=0),axis=1); cum=np.r_[0,np.cumsum(seg)]
    t=np.arange(0,cum[-1],STEP); t=np.r_[t,cum[-1]]
    return np.stack([np.interp(t,cum,P[:,k]) for k in range(3)],1)
if __name__=='__main__':
    d=np.load('_tmp_jbeads2.npz')
    for t in 'LR':
        co=d[t+'co']; nm=d[t+'nm']
        front=((co[:,2]>1.05)&(nm[:,1]<-0.25))|((co[:,2]<=1.05)&((nm[:,2]>0.25)|(nm[:,1]<-0.25)))
        P=contract(co[front]); ch=build(P); sm=[x for c in ch for x in smooth(c)]
        sm=[c for c in sm if plen(c)>=0.06]
        br=bridge(sm); allc=[finish(c) for c in join(sm+br)]; allc=[c for c in allc if plen(c)>=0.06]
        print(t,'rantai',len(sm),'jembatan',len(br),'panjang total m',sum(plen(c) for c in allc))
        np.savez(f'src/stitch_{t}.npz',**{f'c{i}':c for i,c in enumerate(allc)})
        np.savez(f'_tmp_jlines_{t}.npz',**{f'c{i}':c for i,c in enumerate(allc)})
