# Garis jahitan dari panduan-jahitan2.jpg (src/guide3_filter.py -> _tmp_g3_chains.npz) ditembakkan LANGSUNG ke permukaan 3D dengan kamera hasil fit (_tmp_cam2.npy, gambar 1345x1808).
# Tanpa penelusuran manual. Keluaran: src/stitch_g3_{L,R}.npz (kursi: sandaran+dudukan) & src/stitch_g3leg_{L,R}.npz (legrest)
# Jalankan: blender --background --python src/guide3_cast.py
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
P='C:/Users/LENOVO LOQ/Projects/alldila-jok-simulator/'
W,H=1345,1808
bpy.ops.wm.open_mainfile(filepath=P+'SEATS ALLDILA UPDATE 2.blend')
pcam=np.load(P+'_tmp_cam2.npy'); f,D,th,tx,ty,tz,roll=pcam
T=np.array([tx,ty,tz]); fw=np.array([0,np.cos(th),-np.sin(th)]); Cc=T-D*fw
rt=np.cross(fw,[0,0,1.]); rt/=np.linalg.norm(rt); up=np.cross(rt,fw)
cr,sr=np.cos(roll),np.sin(roll); rt,up=cr*rt+sr*up,-sr*rt+cr*up
def bvh(n):
    o=bpy.data.objects[n]; M=np.array(o.matrix_world); me=o.data
    v=np.zeros(len(me.vertices)*3); me.vertices.foreach_get('co',v); v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
    me.calc_loop_triangles(); t=np.zeros(len(me.loop_triangles)*3,np.int64); me.loop_triangles.foreach_get('vertices',t)
    return BVHTree.FromPolygons([tuple(x) for x in v.tolist()],[tuple(x) for x in t.reshape(-1,3).tolist()])
B={'L':{'seat':bvh('Mesh_0.001'),'foot':bvh('Footrest_Kiri_Bantalan.002')},'R':{'seat':bvh('Mesh_0.003'),'foot':bvh('Footrest_Kiri_Bantalan.001')}}
def run(src,pre):
  ch=np.load(P+src); out={('L','seat'):[],('L','foot'):[],('R','seat'):[],('R','foot'):[]}
  J=0.03
  for k in ch.files:
      c=ch[k]; sd='L' if c[:,0].mean()<672 else 'R'; cur=[]; tag=None
      def flush():
          nonlocal cur
          if len(cur)>=3: out[(sd,tag)].append(np.array(cur))
          cur=[]
      for (u,v) in c:
          d=fw+((u-W/2)/f)*rt-((v-H/2)/f)*up; d/=np.linalg.norm(d)
          best=None
          for t,bv in B[sd].items():
              h=bv.ray_cast(Vector(Cc.tolist()),Vector(d.tolist()))
              if h[0] is not None and (best is None or h[3]<best[0]): best=(h[3],t,np.array(h[0]))
          if best is None: flush(); tag=None; continue
          if best[1]!=tag or (cur and np.linalg.norm(best[2]-cur[-1])>J): flush(); tag=best[1]
          cur.append(best[2])
      flush()
  for (sd,t),L in out.items():
      nm=f'stitch_{pre}{"leg" if t=="foot" else ""}_{sd}'
      np.savez(P+f'src/{nm}.npz',**{f'c{i}':c for i,c in enumerate(L)}); print('SAVE',nm,len(L),round(sum(np.linalg.norm(np.diff(c,axis=0),axis=1).sum() for c in L),2))

# potongan pendek garis g4 yang menempel pada jalur X = goresan lengan X yang ikut terlacak -> buang (X digambar terpisah)
_z=np.load(P+'_tmp_g4_chains.npz'); _x=np.load(P+'_tmp_g5r_chains.npz'); _X=np.vstack([_x[k] for k in _x.files]); _k={}
for k in _z.files:
    c=_z[k]
    if len(c)<40 and np.min(np.linalg.norm(c[:,None]-_X[None],axis=2),axis=1).max()<10: continue
    if k in ('c300','c346','c347'): continue   # coretan liar di pinggir list aksen bawah sandaran (tidak ada di panduan)
    _k[k]=c
np.savez(P+'_tmp_g4f_chains.npz',**_k); print('g4 dipertahankan',len(_k),'dari',len(_z.files))
import os
run('_tmp_g4g_chains.npz' if os.path.exists(P+'_tmp_g4g_chains.npz') else '_tmp_g4f_chains.npz','g4');   # g4g = g4f yang sudutnya ditelusuri ulang (src/guide6_retrace.py)
run('_tmp_g5r_chains.npz','g3x')   # g4 = garis asli per-garis (guide4_trace.py), g3x = jahitan silang (guide3_filter.py)
exec(open(P+'src/guide8_front.py',encoding='utf-8').read())   # perpanjang jahitan dudukan ke muka depan (tertutup legrest di panduan)
exec(open(P+'src/guide9_smooth.py',encoding='utf-8').read())   # haluskan goyangan garis
