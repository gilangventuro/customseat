import bpy,numpy as np
bpy.ops.wm.open_mainfile(filepath='C:/Users/LENOVO LOQ/Projects/alldila-jok-simulator/SEATS ALLDILA UPDATE 2.blend')
out={}
for n,k in (('Mesh_0.001','L'),('Mesh_0.003','R'),('Footrest_Kiri_Bantalan.002','FL'),('Footrest_Kiri_Bantalan.001','FR')):
    o=bpy.data.objects[n]; M=np.array(o.matrix_world); me=o.data
    names=[s.material.name if s.material else '' for s in o.material_slots]
    ok=np.array([x.startswith('Bahan') or x.startswith('leather_pattern') for x in names]); okA=np.array([x=='List' or x.startswith('leather_accent') for x in names])
    mi=np.zeros(len(me.polygons),np.int32); me.polygons.foreach_get('material_index',mi); sel=ok[mi]
    c=np.zeros(len(me.polygons)*3); me.polygons.foreach_get('center',c); c=c.reshape(-1,3)
    nm=np.zeros(len(me.polygons)*3); me.polygons.foreach_get('normal',nm); nm=nm.reshape(-1,3)
    c=c@M[:3,:3].T+M[:3,3]; nm=nm@M[:3,:3].T
    out[k+'c']=c[sel]; out[k+'n']=nm[sel]; selA=okA[mi]; out[k+'Ac']=c[selA]; out[k+'An']=nm[selA]
    print('DUMP',k,sel.sum(),c[sel].min(0).round(2),c[sel].max(0).round(2))
np.savez('_tmp_patfaces.npz',**out)
