"""Ekspor armrest besar (kiri & kanan) ke assets/armrest-besar.glb, dalam kerangka koordinat yang sama dengan twin-seat-meshy.glb.
Pakai: blender --background src/armrest_besar_lowpoly.blend --python src/armrest_besar_build.py -- out.glb
Sumber lowpoly dibuat oleh src/armrest_besar_prep.py dari armrestbesar.blend."""
import bpy,bmesh,numpy as np,sys,os
OUT=sys.argv[-1]
XO=float(os.environ.get('XO','1.59')); YO=-1.07; ZO=0.75   # kanan: sisi berukir (-Y asal) menghadap +X, ujung tinggi di belakang
MIR=0.049                                                   # sumbu cermin kursi kiri: x -> 0.049 - x
def mat(name,col,rough):
    m=bpy.data.materials.new(name); m.use_nodes=True
    b=[n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'][0]
    b.inputs['Base Color'].default_value=col; b.inputs['Roughness'].default_value=rough; b.inputs['Metallic'].default_value=0
    m.diffuse_color=col; return m
MATS={'Badan':mat('armbesar_badan',(0.38,0.22,0.09,1),0.6),'Atas':mat('armbesar_atas',(0.02,0.02,0.022,1),0.5)}
out=[]
for part in ('Badan','Atas'):
    src=bpy.data.objects['ArmBesar_'+part]; n=len(src.data.vertices)
    co=np.zeros(n*3); src.data.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    if part=='Badan':   # tepi atas badan sedikit dimasukkan (menyusut ke dalam) supaya tertutup tutup atas -> tidak ada serpihan kulit compang-camping di tepi tutup
        t=np.clip((co[:,2]-float(os.environ.get('Z0','0.36')))/float(os.environ.get('ZR','0.14')),0,1); t=t*t*(3-2*t)
        co=co.copy(); co[:,0]*=1-float(os.environ.get('KX','0.016'))*t; co[:,1]*=1-float(os.environ.get('KY','0.07'))*t
    for side in ('Kanan','Kiri'):
        me=src.data.copy(); me.name=f'ArmBesar_{side}_{part}'
        x=-co[:,1]+XO; y=co[:,0]+YO; z=co[:,2]+ZO
        if side=='Kiri': x=MIR-x
        me.vertices.foreach_set('co',np.stack([x,y,z],1).ravel()); me.update()
        if side=='Kiri':
            bm=bmesh.new(); bm.from_mesh(me); bmesh.ops.reverse_faces(bm,faces=bm.faces[:]); bm.to_mesh(me); bm.free()
        me.materials.clear(); me.materials.append(MATS[part])
        if part=='Badan':   # permukaan badan paling atas (dasar lubang cup holder/slot, ujung tutup) ikut gelap seperti tutup
            me.materials.append(MATS['Atas']); zb=np.array([q.center[2] for q in me.polygons])-ZO
            me.polygons.foreach_set('material_index',(zb>float(os.environ.get('THR','0.64'))).astype(np.int32))
        for p in me.polygons: p.use_smooth=True
        o=bpy.data.objects.new(me.name,me); bpy.context.scene.collection.objects.link(o); out.append(o)
for nme in ('ArmBesar_Badan','ArmBesar_Atas'): bpy.data.objects.remove(bpy.data.objects[nme],do_unlink=True)
bpy.ops.export_scene.gltf(filepath=OUT,export_format='GLB',export_draco_mesh_compression_enable=True,export_draco_mesh_compression_level=10,
    export_draco_position_quantization=14,export_draco_normal_quantization=10,export_materials='EXPORT')
print('DONE',OUT,os.path.getsize(OUT)/1e6,sum(len(o.data.polygons) for o in out))
