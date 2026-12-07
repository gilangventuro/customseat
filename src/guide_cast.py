# Tembak sinar dari kamera hasil fit (_tmp_cam2.npy) lewat tiap titik polyline panduan 2D (_tmp_g2_chains.npz) ke permukaan kursi/legrest di .blend.
# Keluaran: src/stitch_guide.npz  (kunci: seatL_i, seatR_i, footL_i, footR_i = polyline 3D)
import bpy,numpy as np,sys
from mathutils import Vector
from mathutils.bvhtree import BVHTree
P='C:/Users/LENOVO LOQ/Projects/alldila-jok-simulator/'
bpy.ops.wm.open_mainfile(filepath=P+'SEATS ALLDILA UPDATE 2.blend')
W,H=1345,1808
p=np.load(P+'_tmp_cam2.npy')
def cam(p):
    f,D,th,tx,ty,tz,roll=p
    T=np.array([tx,ty,tz]); dirv=np.array([0,np.cos(th),-np.sin(th)]); Cc=T-D*dirv
    fw=dirv; rt=np.cross(fw,[0,0,1.]); rt/=np.linalg.norm(rt); up=np.cross(rt,fw)
    cr,sr=np.cos(roll),np.sin(roll); return Cc,cr*rt+sr*up,-sr*rt+cr*up,fw
Cc,rt,up,fw=cam(p); f=p[0]
dg=bpy.context.evaluated_depsgraph_get()
def bvh(n):
    o=bpy.data.objects[n]; M=np.array(o.matrix_world); me=o.data
    v=np.zeros(len(me.vertices)*3); me.vertices.foreach_get('co',v); v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
    me.calc_loop_triangles(); t=np.zeros(len(me.loop_triangles)*3,np.int64); me.loop_triangles.foreach_get('vertices',t)
    return BVHTree.FromPolygons([tuple(x) for x in v.tolist()],[tuple(x) for x in t.reshape(-1,3).tolist()])
B={'seatL':bvh('Mesh_0.001'),'seatR':bvh('Mesh_0.003'),'footL':bvh('Footrest_Kiri_Bantalan.002'),'footR':bvh('Footrest_Kiri_Bantalan.001')}
z=np.load(P+'_tmp_g2_chains.npz'); chains=[z[k] for k in z.files]
out={}; cnt={}
for c in chains:
    side='L' if c[:,0].mean()<W/2 else 'R'
    cur=[];curk=None
    def flush():
        global cur,curk
        if curk and len(cur)>=4:
            i=cnt.get(curk,0); cnt[curk]=i+1; out[f'{curk}_{i}']=np.array(cur)
        cur=[];curk=None
    for (u,v) in c:
        d=fw+((u-W/2)/f)*rt-((v-H/2)/f)*up; d/=np.linalg.norm(d)
        best=None
        for kind in ('seat','foot'):
            h=B[kind+side].ray_cast(Vector(Cc.tolist()),Vector(d.tolist()))
            if h[0] is not None and (best is None or h[3]<best[0]): best=(h[3],kind,np.array(h[0]))
        if best is None: flush(); continue
        k=best[1]+side
        if k!=curk: flush(); curk=k
        cur.append(best[2])
    flush()
for k,v in out.items(): pass
print('CAST',{k:cnt[k] for k in cnt})
np.savez(P+'src/stitch_guide.npz',**out)
