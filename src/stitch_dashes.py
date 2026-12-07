# Benang jahitan sebagai deretan "jahitan putus-putus" (pita kecil) di atas kulit, mengikuti garis hasil src/stitch_lines.py.
# Dipakai di Blender: make_stitches(seat_obj, polylines, name, material) -> objek baru.
import bpy, bmesh, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
def make_stitches(seat, polylines, name, mat, pitch=0.0075, length=0.0052, width=0.0021, lift=0.0007, depth=0.0006, maxdist=0.02, minlen=0.07, only='pattern', margin=0.008, offs=(0.0,)):
    dg=bpy.context.evaluated_depsgraph_get(); bv=BVHTree.FromObject(seat.evaluated_get(dg),dg)
    slot_ok=[bool(sl.material) and (only is None or only in sl.material.name) for sl in seat.material_slots]; polys=seat.data.polygons
    V=[]; F=[]
    def inside(p,nn,tt):
        if only is None: return True
        sd=np.cross(nn,tt); sd/=np.linalg.norm(sd)+1e-12
        for q in (p,p+sd*margin,p-sd*margin,p+tt*margin,p-tt*margin):
            loc,nor,idx,d=bv.find_nearest(Vector(q))
            if loc is None or not slot_ok[polys[idx].material_index]: return False
        return True
    def snap(p):
        loc,nor,idx,d=bv.find_nearest(Vector(p))
        if loc is None or d>maxdist: return None
        return np.array(loc),np.array(nor)
    for pl in polylines:
        seg=np.linalg.norm(np.diff(pl,axis=0),axis=1); cum=np.r_[0,np.cumsum(seg)]; L=cum[-1]
        if L<minlen: continue
        n=int((L-length)//pitch)+1; off=(L-((n-1)*pitch+length))/2
        for i in range(n):
            s0=off+i*pitch; s1=s0+length
            a=np.array([np.interp(s0,cum,pl[:,k]) for k in range(3)]); b=np.array([np.interp(s1,cum,pl[:,k]) for k in range(3)])
            sa0=snap(a); sb0=snap(b)
            if sa0 is None or sb0 is None: continue
            for lo in offs:
                if lo==0.0: sa,sb=sa0,sb0
                else:   # baris sejajar di samping garis (jahitan ganda): geser sisi permukaan lalu tempel ulang
                    ts=sb0[0]-sa0[0]; ts/=np.linalg.norm(ts)+1e-12
                    sda=np.cross(sa0[1],ts); sda/=np.linalg.norm(sda)+1e-12; sdb=np.cross(sb0[1],ts); sdb/=np.linalg.norm(sdb)+1e-12
                    sa=snap(sa0[0]+sda*lo); sb=snap(sb0[0]+sdb*lo)
                    if sa is None or sb is None: continue
                (pa,na),(pb,nb)=sa,sb
                t=pb-pa; tl=np.linalg.norm(t)
                if tl<1e-6: continue
                t/=tl
                if not (inside(pa,na,t) and inside(pb,nb,t)): continue
                base=len(V); rows=[]
                for p,nn in ((pa,na),(pb,nb)):
                    tt=t-np.dot(t,nn)*nn; tt/=np.linalg.norm(tt)+1e-12; sd=np.cross(nn,tt); sd/=np.linalg.norm(sd)+1e-12
                    top=p+nn*lift; bot=p-nn*depth
                    rows.append([top-sd*width/2,top+sd*width/2,bot+sd*width/2,bot-sd*width/2])
                for r in rows: V+= [tuple(x) for x in r]
                A,B=base,base+4
                for k in range(4):
                    k2=(k+1)%4
                    F.append((A+k,A+k2,B+k2,B+k))
                F.append((A,A+3,A+2,A+1)); F.append((B,B+1,B+2,B+3))
    me=bpy.data.meshes.new(name); me.from_pydata(V,[],F); me.update()
    ob=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(ob)
    me.materials.append(mat)
    for p in me.polygons: p.use_smooth=True
    return ob

def make_cross(seat, polylines, name, mat, pitch=0.0062, half=0.0036, width=0.0030, lift=0.0012, depth=0.0006, maxdist=0.02, minlen=0.03, only=None):
    """jahitan silang (X) sepanjang garis: tiap titik diberi dua pita pendek bersilang 45 derajat terhadap arah garis (seperti jahitan tepi aksen pada foto panduan)"""
    dg=bpy.context.evaluated_depsgraph_get(); bv=BVHTree.FromObject(seat.evaluated_get(dg),dg)
    V=[]; F=[]
    def snap(p):
        loc,nor,idx,d=bv.find_nearest(Vector(p))
        if loc is None or d>maxdist: return None
        return np.array(loc),np.array(nor)
    def ribbon(pa,na,pb,nb):
        t=pb-pa; tl=np.linalg.norm(t)
        if tl<1e-6: return
        t/=tl; base=len(V); rows=[]
        for p,nn in ((pa,na),(pb,nb)):
            tt=t-np.dot(t,nn)*nn; tt/=np.linalg.norm(tt)+1e-12; sd=np.cross(nn,tt); sd/=np.linalg.norm(sd)+1e-12
            top=p+nn*lift; bot=p-nn*depth
            rows.append([top-sd*width/2,top+sd*width/2,bot+sd*width/2,bot-sd*width/2])
        for r in rows: V.extend(tuple(x) for x in r)
        A,Bb=base,base+4
        for k in range(4):
            k2=(k+1)%4; F.append((A+k,A+k2,Bb+k2,Bb+k))
        F.append((A,A+3,A+2,A+1)); F.append((Bb,Bb+1,Bb+2,Bb+3))
    for pl in polylines:
        seg=np.linalg.norm(np.diff(pl,axis=0),axis=1); cum=np.r_[0,np.cumsum(seg)]; L=cum[-1]
        if L<minlen: continue
        n=int(L//pitch)+1
        for i in range(n):
            s=(i+0.5)*L/n
            c=np.array([np.interp(s,cum,pl[:,k]) for k in range(3)])
            a=np.array([np.interp(max(s-pitch*0.6,0),cum,pl[:,k]) for k in range(3)]); b=np.array([np.interp(min(s+pitch*0.6,L),cum,pl[:,k]) for k in range(3)])
            t=b-a; tl=np.linalg.norm(t)
            if tl<1e-6: continue
            t/=tl
            sc=snap(c)
            if sc is None: continue
            pc,nc=sc; tt=t-np.dot(t,nc)*nc; tt/=np.linalg.norm(tt)+1e-12; sd=np.cross(nc,tt); sd/=np.linalg.norm(sd)+1e-12
            for sg in (1,-1):
                d=(tt+sg*sd)/np.sqrt(2)
                e0=snap(pc-d*half); e1=snap(pc+d*half)
                if e0 is None or e1 is None: continue
                ribbon(e0[0],e0[1],e1[0],e1[1])
    me=bpy.data.meshes.new(name); me.from_pydata(V,[],F); me.update()
    ob=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(ob)
    me.materials.append(mat)
    for p in me.polygons: p.use_smooth=True
    return ob
