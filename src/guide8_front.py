# Perpanjang jahitan dudukan (src/stitch_g4_{L,R}.npz) ke muka depan dudukan yang tidak terlihat di panduan (tertutup legrest).
# Ujung garis di tepi depan (y<-1.975, menunduk) diteruskan menyusuri permukaan 3D (tangen diproyeksikan ke bidang singgung)
# sampai kulit motif ('Bahan') habis / dasar. Dijalankan dari akhir src/guide3_cast.py (memakai bpy, np, Vector, BVHTree, P).
STEP=0.004; MAXN=70; LOOK=0.014
def _front_extend(sd,meshname):
    o=bpy.data.objects[meshname]; me=o.data; M=np.array(o.matrix_world)
    v=np.zeros(len(me.vertices)*3); me.vertices.foreach_get('co',v); v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
    me.calc_loop_triangles(); nt=len(me.loop_triangles)
    t=np.zeros(nt*3,np.int64); me.loop_triangles.foreach_get('vertices',t); t=t.reshape(-1,3)
    pi=np.zeros(nt,np.int64); me.loop_triangles.foreach_get('polygon_index',pi)
    mi=np.zeros(len(me.polygons),np.int64); me.polygons.foreach_get('material_index',mi)
    pat=np.array(['Bahan' in (m.name if m else '') for m in me.materials])[mi][pi]
    bv=BVHTree.FromPolygons([tuple(x) for x in v.tolist()],[tuple(x) for x in t.tolist()])
    def near(p):
        h=bv.find_nearest(Vector(p.tolist()))
        return np.array(h[0]),np.array(h[1]),pat[h[2]]
    f=P+f'src/stitch_g4_{sd}.npz'; z=np.load(f); ch=[z[k] for k in z.files]; n_ext=0
    cand=[]
    for i,c in enumerate(ch):
        for rev in (False,True):
            cc=c[::-1] if rev else c
            p=cc[-1]; k=min(6,len(cc)-1); tg=p-cc[-1-k]; tg/=np.linalg.norm(tg)+1e-9
            if p[1]<-1.975 and p[2]<0.92 and tg[2]<-0.5: cand.append([i,rev,p,tg])
    # garis ganda (dua garis sejajar, ujung < 3.5 cm) diperpanjang dengan arah bersama supaya tetap sejajar, tidak melebar
    grp=list(range(len(cand)))
    def fnd(a):
        while grp[a]!=a: a=grp[a]
        return a
    for a in range(len(cand)):
        for b in range(a+1,len(cand)):
            if np.linalg.norm(cand[a][2]-cand[b][2])<0.035: grp[fnd(a)]=fnd(b)
    for a in range(len(cand)):
        m=[b for b in range(len(cand)) if fnd(b)==fnd(a)]; g=np.mean([cand[b][3] for b in m],axis=0); cand[a].append(g/np.linalg.norm(g))
    res=[]
    for a_,(i,rev,p,_t,tg) in enumerate(cand):
        pts=[]; q=p.copy()
        for s_ in range(MAXN):
            q=q+STEP*tg; loc,nrm,ok=near(q)
            if not ok or loc[2]<0.585: break
            ahead=loc+LOOK*tg; la,_,oka=near(ahead)
            if not oka: break
            tg=tg-np.dot(tg,nrm)*nrm
            if abs(tg[0])<0.25: tg[0]*=0.88   # garis hampir tegak lurus: jangan meliuk ke samping di muka depan
            tg/=np.linalg.norm(tg)+1e-9
            q=loc; pts.append(loc)
        res.append(pts)
    # pasangan garis ganda berhenti di titik yang sama (dipangkas ke yang terpendek) supaya ujungnya rapi
    for a_ in range(len(cand)):
        m=[b_ for b_ in range(len(cand)) if fnd(b_)==fnd(a_)]; mn=min(len(res[b_]) for b_ in m)
        if len(m)>1: res[a_]=res[a_][:mn]
    for a_,(i,rev,p,_t,tg) in enumerate(cand):
        pts=res[a_]
        if len(pts)>=3:
            c=ch[i]; cc=c[::-1] if rev else c
            cc=np.vstack([cc,np.array(pts)]); ch[i]=cc[::-1] if rev else cc; n_ext+=1
    np.savez(f,**{f'c{i}':c for i,c in enumerate(ch)}); print('FRONT',sd,'diperpanjang',n_ext)
for _sd,_mn in (('R','Mesh_0.003'),('L','Mesh_0.001')): _front_extend(_sd,_mn)
