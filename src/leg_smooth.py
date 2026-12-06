import numpy as np
def smooth_beads(me,TH=0.0004,RING=2,IT=40,SM=1,MINLOOP=3000,MAXD=0.003):
    """ratakan tonjolan manik jahitan timbul pada legrest. Simpul kembar (jahitan UV) disatukan berdasarkan posisi agar tidak retak."""
    NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    nm=np.zeros(NV*3); me.vertices.foreach_get('normal',nm); nm=nm.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    _,uid=np.unique(np.round(co/6e-4).astype(np.int64),axis=0,return_inverse=True); uid=uid.ravel(); NU=uid.max()+1
    cnt=np.bincount(uid,minlength=NU).astype(float)
    P=np.zeros((NU,3)); np.add.at(P,uid,co); P/=cnt[:,None]
    N=np.zeros((NU,3)); np.add.at(N,uid,nm); N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-9)
    e=np.unique(np.sort(uid[ed],axis=1),axis=0); e=e[e[:,0]!=e[:,1]]
    deg=np.maximum(np.bincount(e.ravel(),minlength=NU).astype(float),1)
    def lap(s):
        sm=np.zeros_like(s); np.add.at(sm,e[:,0],s[e[:,1]]); np.add.at(sm,e[:,1],s[e[:,0]]); return sm/(deg[:,None] if s.ndim>1 else deg)
    s=P.copy()
    for _ in range(SM): s=0.5*s+0.5*lap(s)
    r=np.linalg.norm(P-s,axis=1)
    w=(np.abs(r)>TH).astype(float)
    for _ in range(RING):
        a=np.zeros(NU); np.add.at(a,e[:,0],w[e[:,1]]); np.add.at(a,e[:,1],w[e[:,0]]); w=np.maximum(w,(a>0).astype(float))
    w=0.5*w+0.5*lap(w)
    lp=np.zeros(len(me.loops),dtype=np.int64); me.loops.foreach_get('edge_index',lp)
    bnd=np.bincount(lp,minlength=len(me.edges))==1
    be=uid[ed[bnd]]; par=np.arange(NU)
    def fd(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    for x,y in be:
        rx,ry=fd(x),fd(y)
        if rx!=ry: par[rx]=ry
    bv=np.unique(be.ravel()); rt=np.array([fd(x) for x in bv]); ur,cn=np.unique(rt,return_counts=True)
    big=set(ur[cn>MINLOOP].tolist())   # hanya tepi panjang (keliling bahan) dibekukan; lubang manik kecil tetap diratakan
    fz=np.zeros(NU); fz[bv[[r in big for r in rt]]]=1.0   # tepi terbuka (jahitan bahan) dibekukan agar bentuk tidak menyusut
    for _ in range(2):
        a=np.zeros(NU); np.add.at(a,e[:,0],fz[e[:,1]]); np.add.at(a,e[:,1],fz[e[:,0]]); fz=np.maximum(fz,(a>0).astype(float))
    w=w*(1-fz)
    c=P.copy()
    for _ in range(IT):
        sm=lap(c); c=c+(0.5*w)[:,None]*(sm-c)
    dl=c-P; nl=np.linalg.norm(dl,axis=1,keepdims=True); dl=dl*np.minimum(1,MAXD/np.maximum(nl,1e-12))   # perpindahan dibatasi agar bentuk tidak berubah
    new=co+dl[uid]
    me.vertices.foreach_set('co',new.ravel()); me.update()
    return int((w>0.05).sum()),NU
