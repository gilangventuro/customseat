"""Siapkan armrestbesar.blend untuk situs: buang pulau liar, terapkan transform, decimate.
Pakai: blender --background armrestbesar.blend --python src/armrest_besar_prep.py -- out.blend
Hasil: 2 objek (ArmBesar_Badan, ArmBesar_Atas) dalam koordinat file asli (panjang=X, tinggi=Z, tebal=Y, sisi berukir = -Y)."""
import bpy,bmesh,sys,os
out=sys.argv[-1]
TB=int(os.environ.get('TB','120000')); TT=int(os.environ.get('TT','60000'))
def keep_big(o,minf):
    bpy.context.view_layer.objects.active=o; o.select_set(True)
    bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    bm=bmesh.new(); bm.from_mesh(o.data); bm.faces.ensure_lookup_table()
    seen=set(); kill=[]
    for f in bm.faces:
        if f.index in seen: continue
        st=[f]; seen.add(f.index); fs=[]
        while st:
            c=st.pop(); fs.append(c)
            for e in c.edges:
                for g in e.link_faces:
                    if g.index not in seen: seen.add(g.index); st.append(g)
        if len(fs)<minf: kill+=fs
    bmesh.ops.delete(bm,geom=kill,context='FACES')
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS')
    bm.to_mesh(o.data); bm.free()
def dec(o,target):
    n=len(o.data.polygons); m=o.modifiers.new('d','DECIMATE'); m.ratio=min(1,target/n)
    bpy.context.view_layer.objects.active=o
    bpy.ops.object.modifier_apply(modifier=m.name)
    for p in o.data.polygons: p.use_smooth=True
    print('FACES',o.name,n,'->',len(o.data.polygons))
a=bpy.data.objects['Mesh_0']; b=bpy.data.objects['Mesh_0.001']
a.name='ArmBesar_Badan'; b.name='ArmBesar_Atas'
keep_big(a,20000); keep_big(b,20000)
dec(a,TB); dec(b,TT)
bpy.ops.wm.save_as_mainfile(filepath=out)
