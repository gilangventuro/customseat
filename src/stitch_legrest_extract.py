"""Ambil geometri legrest (kiri & kanan) dari GLB -> _tmp_lg1.npz: titik, normal (diarahkan keluar), selisih terhadap permukaan yang dihaluskan (d<0 = alur), material per titik.
Pakai: blender --background --python src/stitch_legrest_extract.py -- 12"""
import bpy,numpy as np,sys,os
P='C:/Users/LENOVO LOQ/Projects/alldila-jok-simulator/'
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=P+'assets/twin-seat-meshy.glb')
out={}
for t,n in (('R','Footrest_Kanan_Bantalan'),('L','Footrest_Kiri_Bantalan')):
    o=bpy.data.objects[n]; me=o.data; NV=len(me.vertices); M=np.array(o.matrix_world)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)@M[:3,:3].T+M[:3,3]
    nm=np.zeros(NV*3); me.vertices.foreach_get('normal',nm); nm=nm.reshape(-1,3)@M[:3,:3].T
    nm*=np.sign(np.median(((co-co.mean(0))*nm).sum(1)))
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    deg=np.bincount(ed.ravel(),minlength=NV).astype(float); x=co.copy()
    for _ in range(int(sys.argv[-1]) if sys.argv[-1].isdigit() else 12):
        s=np.zeros_like(x); np.add.at(s,ed[:,0],x[ed[:,1]]); np.add.at(s,ed[:,1],x[ed[:,0]]); x=0.5*x+0.5*s/np.maximum(deg,1)[:,None]
    d=((co-x)*nm).sum(1)
    pm=np.zeros(len(me.polygons),dtype=np.int32); me.polygons.foreach_get('material_index',pm)
    cnt=np.zeros(len(me.polygons),dtype=np.int32); me.polygons.foreach_get('loop_total',cnt)
    li=np.zeros(len(me.loops),dtype=np.int64); me.loops.foreach_get('vertex_index',li)
    vm=np.zeros(NV,dtype=np.int32); vm[li]=np.repeat(pm,cnt)
    out[t+'co']=co; out[t+'nm']=nm; out[t+'d']=d; out[t+'vm']=vm; out[t+'mats']=np.array([m.name for m in me.materials])
np.savez(P+'_tmp_lg1.npz',**out)
