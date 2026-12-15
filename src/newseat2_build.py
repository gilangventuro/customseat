# Bangun GLB situs dari "SEATS ALLDILA UPDATE 2.blend" klaster 2 (seat Meshy baru: Mesh_0 / Mesh_0.001 + semua aksesori sudah dipasang user).
# Jalankan: blender --background --python src/newseat2_build.py -- <out.glb>   (butuh _tmp_tex/* dari newseat2_classmap.py & newseat2_tex.py)
import bpy,bmesh,numpy as np,json,math,sys,re,os
P='C:/Users/LENOVO LOQ/Projects/alldila-jok-simulator/'
OUT=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else P+'_tmp_new2.glb'
DX=0.0; DEC=float(os.environ.get('DEC','0.5'))
RAW=os.environ.get('RAW','1')=='1'   # kursi (dudukan+sandaran) persis dari file Blender: tanpa decimate/perbaikan otomatis
RIM=os.environ.get('RIM','0')=='1'   # rapikan kulit di sekeliling tepi cangkang sandaran (dinding samping tidak bergelombang) walau kursi lain RAW
def log(*a): print(*a,flush=True)
bpy.ops.wm.open_mainfile(filepath=P+'SEATS ALLDILA UPDATE 2.blend')
for m in [m for m in bpy.data.materials if m.users==0]: bpy.data.materials.remove(m)
# ---- armrest versi 2 (Silinder, Silinder.001) & versi 3 (Silinder.006 kiri, Silinder.002 kanan; lubang cup sudah tertutup di mesh) disimpan user di posisi berbeda di file Blender -> sejajarkan semuanya ke posisi kursi
_V3LIDS={}; _FIT=[]; _PLATE0={}; _PLATE_RND={}
_V3=all(n in bpy.data.objects for n in ('Silinder','Silinder.006'))   # sisi kanan armrest Ambassador sudah dihapus user dari file Blender (kanan hanya Alpha)
if _V3:
    def _wv(o):
        M=np.array(o.matrix_world); v=np.zeros(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',v); return v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
    def _sv(o,w):
        o.parent=None; o.matrix_world.identity(); o.data.vertices.foreach_set('co',w.ravel()); o.data.update()
    _M3={}
    for _n,_side in [x for x in (('Silinder',-1),('Silinder.006',-1),('Silinder.001',1),('Silinder.002',1)) if x[0] in bpy.data.objects]:
        _o=bpy.data.objects[_n]; _w=_wv(_o); _M3[_n]=np.array(_o.matrix_world)[:3,:3]
        _w[:,0]+=(-1.502-_w[:,0].min()) if _side<0 else (1.588-_w[:,0].max())   # sisi luar armrest di x=-1.502 (kiri) / 1.588 (kanan), seperti versi 2 semula
        _sv(_o,_w)
    log('armrest versi 2 & 3 disejajarkan')
    # ---- versi 3: ratakan & haluskan tutup lubang cup (tutup = slot bahan 4 & 5): permukaan tutup disamakan dengan permukaan sekitar (fit kuadratik) dan normal dihaluskan, sehingga tepi lubang tidak tampak
    for _n in [x for x in ('Silinder.006','Silinder.002') if x in bpy.data.objects]:
        _o=bpy.data.objects[_n]
        _bm=bmesh.new(); _bm.from_mesh(_o.data); _bm.faces.ensure_lookup_table()   # permukaan tutup (ngon 32 sisi) dipecah jadi cincin2 halus supaya mengikuti lengkung strip (tidak bergelombang)
        _nf=0
        for _f in [f for f in _bm.faces if len(f.verts)==32 and f.material_index in (4,5) and np.mean([v.co.z for v in f.verts])>1.40]:
            for _ in range(6): bmesh.ops.inset_region(_bm,faces=[_f],thickness=0.017,depth=0.0,use_even_offset=True,use_boundary=True)
            bmesh.ops.poke(_bm,faces=[_f]); _nf+=1
        _bm.to_mesh(_o.data); _bm.free(); _o.data.update(); log('tutup cup dipecah halus',_n,_nf,'poly',len(_o.data.polygons))
        _me=_o.data; _w=_wv(_o); _flip=np.linalg.det(_M3[_n])<0
        _mi=np.zeros(len(_me.polygons),dtype=np.int64); _me.polygons.foreach_get('material_index',_mi)
        _lp=np.zeros(len(_me.loops),dtype=np.int64); _me.loops.foreach_get('vertex_index',_lp)
        _st=np.zeros(len(_me.polygons),dtype=np.int64); _me.polygons.foreach_get('loop_start',_st)
        _tt=np.zeros(len(_me.polygons),dtype=np.int64); _me.polygons.foreach_get('loop_total',_tt)
        _N=np.array([c.vector for c in _me.corner_normals],dtype=np.float64) if False else None
        _N=np.zeros(len(_me.loops)*3); _me.corner_normals.foreach_get('vector',_N); _N=_N.reshape(-1,3)   # normal lain dibiarkan seperti aslinya (sama seperti Ambassador 1); normal tutup cup memakai konvensi yang sama (dunia -> lokal objek)
        _lidv=[]
        for _k in (4,5):
            _ps=np.nonzero(_mi==_k)[0]
            if len(_ps): _lidv.append(np.unique(np.concatenate([_lp[_st[i]:_st[i]+_tt[i]] for i in _ps])))
        _alllid=np.unique(np.concatenate(_lidv)) if _lidv else np.zeros(0,np.int64)
        for _lv in _lidv:
            # tutup dirapatkan ke tepi lubang (tutup asli melebar ~1 cm melewati lubang -> membentuk "plat"/gundukan di sisi strip): skala radial per sudut sampai tepat di tepi lubang (+0,4 mm)
            _c0=_w[_lv,:2].mean(0); _dl=np.hypot(*(_w[_lv,:2]-_c0).T); _tl=np.arctan2(_w[_lv,1]-_c0[1],_w[_lv,0]-_c0[0]); _zt0=float(np.median(_w[_lv,2][_w[_lv,2]>1.40]))
            _do=np.hypot(_w[:,0]-_c0[0],_w[:,1]-_c0[1]); _to=np.arctan2(_w[:,1]-_c0[1],_w[:,0]-_c0[0]); _nb=36
            _ho=np.nonzero((_w[:,2]>_zt0-0.03)&(_do>0.06)&(_do<_dl.max()+0.03)&~np.isin(np.arange(len(_w)),_alllid))[0]
            _bo=((_to[_ho]+np.pi)/(2*np.pi)*_nb).astype(int)%_nb; _bl2=((_tl+np.pi)/(2*np.pi)*_nb).astype(int)%_nb
            _sb=np.ones(_nb)
            for _b in range(_nb):
                _m1=_bo==_b; _m2=_bl2==_b
                if _m1.any() and _m2.any(): _sb[_b]=min(1.0,(float(_do[_ho][_m1].min())+0.0012)/float(_dl[_m2].max()))
            _ctr=(np.arange(_nb)+0.5)/_nb*2*np.pi-np.pi; _sv_=np.interp(_tl,np.concatenate([_ctr-2*np.pi,_ctr,_ctr+2*np.pi]),np.tile(_sb,3))
            _w[_lv,0]=_c0[0]+(_w[_lv,0]-_c0[0])*_sv_; _w[_lv,1]=_c0[1]+(_w[_lv,1]-_c0[1])*_sv_
            log('tutup dirapatkan ke lubang',_n,'skala min',round(float(_sb.min()),3),'maks',round(float(_sb.max()),3),'rim',round(float(_dl.min()),3),round(float(_dl.max()),3))
            _c=_w[_lv,:2].mean(0); _R=float(np.hypot(*(_w[_lv,:2]-_c).T).max()); _d=np.hypot(_w[:,0]-_c[0],_w[:,1]-_c[1])
            _V3LIDS.setdefault(_n,[]).append((float(_c[0]),float(_c[1]),float(np.ptp(_w[_lv,0])/2),float(np.ptp(_w[_lv,1])/2)))
            _zt=float(np.median(_w[_lv,2][_w[_lv,2]>1.40])); _ring=np.nonzero((_d>_R+0.02)&(_d<_R+0.10)&(np.abs(_w[:,0]-_c[0])<0.115)&(np.abs(_w[:,2]-_zt)<0.05)&~np.isin(np.arange(len(_w)),_alllid))[0]
            _x=_w[_ring,0]-_c[0]; _y=_w[_ring,1]-_c[1]; _A=np.stack([np.ones_like(_x),_x,_y,_x*_x,_x*_y,_y*_y],1)   # permukaan sekitar lubang (strip kayu melengkung ke samping)
            _cf=np.linalg.lstsq(_A,_w[_ring,2],rcond=None)[0]
            _f=lambda x,y:_cf[0]+_cf[1]*x+_cf[2]*y+_cf[3]*x*x+_cf[4]*x*y+_cf[5]*y*y
            _cfc=_cf.copy(); _cc0=_c.copy()
            _top=_lv[_w[_lv,2]>1.40]
            _Sx=np.nonzero(~np.isin(np.arange(len(_w)),_alllid)&(_w[:,2]>1.38)&(_d<_R+0.015)&(_d>0.09))[0]; _rS=_w[_Sx,2]-_f(_w[_Sx,0]-_c[0],_w[_Sx,1]-_c[1]); _okx=np.abs(_rS)<0.003; _Sx=_Sx[_okx]; _rS=_rS[_okx]
            from mathutils import kdtree as _kdtP
            _kP=_kdtP.KDTree(len(_Sx)); [_kP.insert((float(_w[v,0]),float(_w[v,1]),0.0),int(n)) for n,v in enumerate(_Sx)]; _kP.balance()
            _FIT.append((_cc0,_cfc,_kP,_rS.copy(),_R))
            _w[_top,2]=_f(_w[_top,0]-_c[0],_w[_top,1]-_c[1])+0.0012   # tutup sedikit di atas strip (cegah z-fighting di tepi lingkaran)
            _lm=np.isin(_lp,_top)   # hanya loop milik tutup (loop strip di sekitarnya tidak ditimpa penuh: di bahu strip yang melengkung fit kuadratik tidak berlaku -> muncul 'telinga' abu2)
            _gx=_cf[1]+2*_cf[3]*(_w[_lp[_lm],0]-_c[0])+_cf[4]*(_w[_lp[_lm],1]-_c[1]); _gy=_cf[2]+_cf[4]*(_w[_lp[_lm],0]-_c[0])+2*_cf[5]*(_w[_lp[_lm],1]-_c[1])
            _nn=np.stack([-_gx,-_gy,np.ones_like(_gx)],1); _nn=_nn/np.linalg.norm(_nn,axis=1)[:,None]
            _isr=np.zeros(len(_w),bool); _isr[_ring]=True; _rl=_isr[_lp]   # normal tutup = fit kuadratik dari normal asli strip kayu di sekitarnya (konvensi sama, tanpa batas lingkaran)
            _rx=_w[_lp[_rl],0]-_c[0]; _ry=_w[_lp[_rl],1]-_c[1]; _RA=np.stack([np.ones_like(_rx),_rx,_ry,_rx*_rx,_rx*_ry,_ry*_ry],1)
            _qx=_w[_lp[_lm],0]-_c[0]; _qy=_w[_lp[_lm],1]-_c[1]; _QA=np.stack([np.ones_like(_qx),_qx,_qy,_qx*_qx,_qx*_qy,_qy*_qy],1)
            _cN=[np.linalg.lstsq(_RA,_N[_rl][:,_j],rcond=None)[0] for _j in range(3)]
            _nl=np.stack([_QA@_cN[_j] for _j in range(3)],1); _nl=_nl/np.linalg.norm(_nl,axis=1)[:,None]
            _bl=np.nonzero((_d[_lp]>_R+0.012)&(_d[_lp]<_R+0.07)&(np.abs(_w[_lp,0]-_c[0])>0.112)&(_w[_lp,2]>1.40)&~np.isin(_lp,_alllid))[0]   # tepi hitam di luar lebar strip kayu: normal mengikuti tepi hitam sekitarnya (bukan normal strip) supaya tidak tampak kelabu
            if len(_bl):
                from mathutils import kdtree as _kdt
                _kk=_kdt.KDTree(len(_bl)); [_kk.insert((float(_w[_lp[i],0]),float(_w[_lp[i],1]),float(_w[_lp[i],2])),int(n)) for n,i in enumerate(_bl)]; _kk.balance()
                _ql=np.nonzero(_lm)[0]; _nb=np.array([_N[_bl[_kk.find((float(_w[_lp[i],0]),float(_w[_lp[i],1]),float(_w[_lp[i],2])))[1]]] for i in _ql])
                _t=np.clip((np.abs(_qx)-0.100)/0.016,0,1); _t=(_t*_t*(3-2*_t))[:,None]; _nl=(1-_t)*_nl+_t*_nb; _nl=_nl/np.linalg.norm(_nl,axis=1)[:,None]
            log('normal strip rata2',np.round(_N[_rl].mean(0),3),'normal tutup rata2',np.round(_nl.mean(0),3),'lama',np.round((_nn@_M3[_n]).mean(0),3))
            _N[_lm]=_nl
            # zona peralihan 6 mm di strip sekeliling tutup: normal dicampur ke fit (turun halus ke normal asli), pudar ke samping supaya bahu strip tidak ikut
            from mathutils import kdtree as _kdt2
            _k2=_kdt2.KDTree(len(_top)); [_k2.insert((float(_w[v,0]),float(_w[v,1]),float(_w[v,2])),int(n)) for n,v in enumerate(_top)]; _k2.balance()
            _cd=np.nonzero((~np.isin(_lp,_alllid))&(_d[_lp]<_R+0.02)&(_w[_lp,2]>1.40))[0]
            _dd=np.array([_k2.find((float(_w[_lp[i],0]),float(_w[_lp[i],1]),float(_w[_lp[i],2])))[2] for i in _cd])
            _sx=np.clip((np.abs(_w[_lp[_cd],0]-_c[0])-0.070)/0.030,0,1); _lat=1-_sx*_sx*(3-2*_sx)
            _wb=np.clip(1-_dd/0.006,0,1); _wb=_wb*_wb*(3-2*_wb)*_lat
            _ax=_w[_lp[_cd],0]-_c[0]; _ay=_w[_lp[_cd],1]-_c[1]; _AA=np.stack([np.ones_like(_ax),_ax,_ay,_ax*_ax,_ax*_ay,_ay*_ay],1)
            _n2=np.stack([_AA@_cN[_j] for _j in range(3)],1); _n2=_n2/np.linalg.norm(_n2,axis=1)[:,None]
            _n3=(1-_wb[:,None])*_N[_cd]+_wb[:,None]*_n2; _N[_cd]=_n3/np.linalg.norm(_n3,axis=1)[:,None]
            log('tutup cup diratakan',_n,'zt',round(_zt,3),'bidang',np.round(_cf[:3],3),'R',round(_R,3),'ring',len(_ring),'top',len(_top),'loops',int(_lm.sum()))
        # ---- seluruh permukaan atas strip kayu (di sekitar kedua tutup) diberi normal halus dari fit kubik satu bidang: bayangan/pantulan merata, tidak ada lingkaran/gelombang walau warna gelap
        _ls=_V3LIDS.get(_n,[])
        if _ls:
            _cx=float(np.mean([l[0] for l in _ls])); _y0=min(l[1]-l[3] for l in _ls)-0.02; _y1=max(l[1]+l[3] for l in _ls)+0.02
            _rg=np.nonzero((_w[:,2]>1.40)&(np.abs(_w[:,0]-_cx)<0.095)&(_w[:,1]>_y0)&(_w[:,1]<_y1))[0]
            _T=[(i,j) for i in range(4) for j in range(4) if i+j<=3]
            def _bs(x,y): return np.stack([x**i*y**j for i,j in _T],1)
            _ok=np.ones(len(_rg),bool)
            for _it in range(4):
                _cc=np.linalg.lstsq(_bs(_w[_rg[_ok],0]-_cx,_w[_rg[_ok],1]),_w[_rg[_ok],2],rcond=None)[0]
                _res=_bs(_w[_rg,0]-_cx,_w[_rg,1])@_cc-_w[_rg,2]; _ok=np.abs(_res)<0.0025
            _pl=np.nonzero((_w[_lp,2]>1.40)&(np.abs(_w[_lp,0]-_cx)<0.115)&(_w[_lp,1]>_y0-0.03)&(_w[_lp,1]<_y1+0.03))[0]
            _px=_w[_lp[_pl],0]-_cx; _py=_w[_lp[_pl],1]
            _gx=sum(_cc[k]*i*_px**max(i-1,0)*_py**j for k,(i,j) in enumerate(_T)); _gy=sum(_cc[k]*j*_px**i*_py**max(j-1,0) for k,(i,j) in enumerate(_T))
            _nf=np.stack([-_gx,-_gy,np.ones_like(_gx)],1); _nf=_nf/np.linalg.norm(_nf,axis=1)[:,None]
            _sm=lambda v:(lambda t:t*t*(3-2*t))(np.clip(v,0,1))
            _wt=(1-_sm((np.abs(_px)-0.070)/0.030))*_sm((_py-(_y0-0.03))/0.03)*_sm(((_y1+0.03)-_py)/0.03)
            _wt=_wt*(np.einsum('ij,ij->i',_N[_pl],_nf)>0.5)
            _nm=(1-_wt[:,None])*_N[_pl]+_wt[:,None]*_nf; _N[_pl]=_nm/np.linalg.norm(_nm,axis=1)[:,None]
            log('strip kayu dihaluskan',_n,'fit verts',int(_ok.sum()),'/',len(_rg),'resid mm',round(float(np.abs(_res[_ok]).mean()*1000),3),'loops',len(_pl),'terpakai',int((_wt>0.5).sum()))
        _sv(_o,_w); _me.normals_split_custom_set(_N.tolist()); _me.update()
        # ---- PELAT KAYU HALUS: satu permukaan menutup kedua tutup cup dan strip di antaranya (mengikuti kontur strip, tepi meruncing menyatu ke strip); tonjolan strip di bawah pelat diratakan -> bulatan tidak tampak, permukaan flat rata
        # ---- lubang kotak (kantong) di strip kayu setelah kedua cup: pelat diperpanjang menutupinya. Batas lubang dideteksi dari dasar kantong (z 1.10-1.27); permukaan acuan = fit kuadratik strip di sekelilingnya + residu
        _nrect=0
        if _ls and os.environ.get('RECTHOLE','1')=='1':
            _cx_=float(np.mean([l[0] for l in _ls])); _yc_=max(l[1] for l in _ls)
            _fl=np.nonzero((_w[:,2]>1.10)&(_w[:,2]<1.27)&(_w[:,0]>-1.44)&(_w[:,0]<-1.22)&(_w[:,1]>-1.26)&(_w[:,1]<-0.93))[0]   # kantong kotak: x -1,40..-1,26 & y -1,21..-0,97 (koordinat setelah disejajarkan)
            if len(_fl)>200:
                _rx0,_rx1=float(_w[_fl,0].min())-0.012,float(_w[_fl,0].max())+0.012; _ry0,_ry1=float(_w[_fl,1].min())-0.012,float(_w[_fl,1].max())+0.012
                _rc=np.array([(_rx0+_rx1)/2,(_ry0+_ry1)/2])
                _cand=np.nonzero((_w[:,2]>1.25)&(np.abs(_w[:,0]-_cx_)<0.115)&(_w[:,1]>_ry0-0.10)&(_w[:,1]<_ry1+0.10)&~((_w[:,0]>_rx0-0.02)&(_w[:,0]<_rx1+0.02)&(_w[:,1]>_ry0-0.02)&(_w[:,1]<_ry1+0.02)))[0]
                _ck=np.round(_w[_cand,0]/0.004).astype(np.int64)*100000+np.round(_w[_cand,1]/0.004).astype(np.int64)
                _o2=np.lexsort((_w[_cand,2],_ck)); _cs_=_ck[_o2]; _last=np.r_[_cs_[1:]!=_cs_[:-1],True]; _cm=dict(zip(_cs_[_last],_w[_cand[_o2],2][_last]))
                _cand=_cand[_w[_cand,2]>=np.array([_cm[k] for k in _ck])-0.002]   # hanya permukaan atas (maks per sel 4 mm)
                _x=_w[_cand,0]-_rc[0]; _y=_w[_cand,1]-_rc[1]; _A=np.stack([np.ones_like(_x),_x,_y,_x*_x,_x*_y,_y*_y],1); _okr=np.ones(len(_cand),bool)
                for _it in range(5):
                    _cfr=np.linalg.lstsq(_A[_okr],_w[_cand[_okr],2],rcond=None)[0]; _rr=_w[_cand,2]-_A@_cfr; _okr=np.abs(_rr)<0.004
                _rr=_rr[_okr]; _cand=_cand[_okr]
                from mathutils import kdtree as _kdtR
                _kR=_kdtR.KDTree(len(_cand)); [_kR.insert((float(_w[v,0]),float(_w[v,1]),0.0),int(n)) for n,v in enumerate(_cand)]; _kR.balance()
                _FIT.append((_rc.copy(),_cfr,_kR,_rr.copy(),0.1)); _nrect=1; _RECTB=(_rx0,_rx1,_ry0,_ry1)
                log('lubang kotak ditemukan',_n,'x',round(_rx0,3),round(_rx1,3),'y',round(_ry0,3),round(_ry1,3),'ring',len(_cand),'resid mm',round(float(np.abs(_rr).mean()*1000),3))
        if _ls and len(_FIT)>=len(_ls)+_nrect:
            _fits=_FIT[-(len(_ls)+_nrect):]; _cxp=float(np.mean([l[0] for l in _ls])); _ylo=min(l[1]-l[3] for l in _ls)-0.030; _yhi=(_RECTB[3] if _nrect else max(l[1]+l[3] for l in _ls))+0.030; _HX=0.118; _TP=0.004
            _smp=lambda v:(lambda t:t*t*(3-2*t))(np.clip(v,0,1))
            def _Fz(px,py):
                zs=[]
                for (c0,cf,kp,rs,R0) in _fits:
                    x=px-c0[0]; y=py-c0[1]; z0=cf[0]+cf[1]*x+cf[2]*y+cf[3]*x*x+cf[4]*x*y+cf[5]*y*y
                    nn=kp.find_n((float(px),float(py),0.0),12); ww=np.array([1.0/(q[2]+0.002)**2 for q in nn]); zs.append(z0+float((ww*rs[[q[1] for q in nn]]).sum()/ww.sum()))
                z=zs[0]
                for _q in range(1,len(zs)):   # campuran berurutan antar tutup/lubang menurut y
                    _t=(py-_fits[_q-1][0][1])/(_fits[_q][0][1]-_fits[_q-1][0][1])
                    wy=_smp((_t-0.25)/0.5) if _q==1 else _smp((_t-0.30)/0.35)   # lubang kotak: peralihan di zona tumpang tindih kedua fit
                    z=z*(1-wy)+zs[_q]*wy
                return z
            _gx=np.arange(_cxp-_HX,_cxp+_HX+1e-6,0.004); _gy=np.arange(_ylo,_yhi+1e-6,0.004); _nx=len(_gx); _ny=len(_gy)
            _FG=np.array([[_Fz(x,y) for x in _gx] for y in _gy])   # [ny,nx]
            def _blur(A,r,n=3):
                for _ in range(n):
                    for ax in (0,1):
                        pad=[(0,0),(0,0)]; pad[ax]=(r,r); B=np.pad(A,pad,mode='edge'); k=np.ones(2*r+1)/(2*r+1)
                        A=np.apply_along_axis(lambda v:np.convolve(v,k,mode='valid'),ax,B)
                return A
            _FG=_blur(_FG,2)   # permukaan acuan dihaluskan (bintik interpolasi di dekat tepi lubang membuat bayangan kotak-kotak)
            _XX,_YY=np.meshgrid(_gx,_gy)
            _tt=_smp((_HX-np.abs(_XX-_cxp))/_TP)*_smp((_YY-_ylo)/_TP)*_smp((_yhi-_YY)/_TP)
            _PZ=_FG+0.0008*_tt-0.004*(1-_tt)   # sementara; dihitung ulang dengan tinggi strip nyata setelah bm dibuat
            _dFy,_dFx=np.gradient(_FG,0.004,0.004); _PN=np.stack([-_dFx,-_dFy,np.ones_like(_dFx)],-1); _PN=_PN/np.linalg.norm(_PN,axis=-1,keepdims=True)
            _bm=bmesh.new(); _bm.from_mesh(_me); _bm.verts.ensure_lookup_table(); _bm.faces.ensure_lookup_table()
            bmesh.ops.delete(_bm,geom=[_bm.verts[int(i)] for i in _alllid],context='VERTS')   # silinder tutup cup lama dibuang (tertutup pelat): tidak ada sisa tepi/titik di bawah pelat
            _bm.verts.ensure_lookup_table(); _bm.faces.ensure_lookup_table()
            _nv0=len(_bm.verts); _nf0=len(_bm.faces); _nl0=sum(len(f.verts) for f in _bm.faces)
            _PZ=_FG+0.0008*_tt-0.0015*(1-_tt)   # tepi pelat curam (menyelam ke bawah strip dalam ~7 mm): garis temu tipis, tidak ada pita sebidang/z-fighting
            _VV=[[None]*_nx for _ in range(_ny)]
            for _j in range(_ny):
                for _i in range(_nx): _VV[_j][_i]=_bm.verts.new((float(_gx[_i]),float(_gy[_j]),float(_PZ[_j,_i])))
            # ujung depan pelat (sisi ylo) dibulatkan seperti Ambassador 1: sudut atas-bawah pelat berjari-jari _RC; di luar lengkung diisi hitam (lihat pembagian bahan); ujung atas (tengah strip kayu) tetap
            _RC=float(os.environ.get('PLATERC','0.09')); _yc=_ylo+5.0
            def _sdf(x,y):
                qx=abs(x-_cxp)-(_HX-_RC); qy=abs(y-_yc)-(5.0-_RC)
                return math.hypot(max(qx,0.0),max(qy,0.0))+min(max(qx,qy),0.0)-_RC
            _sn=0
            for _j in range(1,_ny):
                if _gy[_j]>_ylo+_RC+0.01: break
                for _i in range(1,_nx-1):
                    _x=float(_gx[_i]); _y=float(_gy[_j]); _d=_sdf(_x,_y)
                    if abs(_d)<0.0030:
                        _e=1e-4; _g=np.array([(_sdf(_x+_e,_y)-_sdf(_x-_e,_y)),(_sdf(_x,_y+_e)-_sdf(_x,_y-_e))]); _g=_g/max(np.linalg.norm(_g),1e-9)
                        _VV[_j][_i].co.x=_x-_d*_g[0]; _VV[_j][_i].co.y=_y-_d*_g[1]; _sn+=1
            _PLATE_RND[_n]=(_cxp,_ylo,_HX,_RC,_yc); log('ujung pelat dibulatkan',_n,'R',_RC,'titik disejajarkan',_sn)
            _wind=-1 if os.environ.get('PLATEFLIP','0')=='1' else 1
            for _j in range(_ny-1):
                for _i in range(_nx-1):
                    _q=[_VV[_j][_i],_VV[_j][_i+1],_VV[_j+1][_i+1],_VV[_j+1][_i]][::_wind]
                    _fq=_bm.faces.new(_q); _fq.material_index=4
            # tonjolan strip di bawah pelat diratakan (hanya diturunkan, tidak pernah dinaikkan)
            _bm.verts.ensure_lookup_table(); _cl=0
            for _v in _bm.verts[:_nv0]:
                _x,_y,_z=_v.co
                if _z>1.34 and abs(_x-_cxp)<_HX and _ylo<_y<_yhi:
                    _fi=(_x-(_cxp-_HX))/0.004; _fj=(_y-_ylo)/0.004; _i=min(max(int(_fi),0),_nx-2); _j=min(max(int(_fj),0),_ny-2); _u=min(max(_fi-_i,0.0),1.0); _vv=min(max(_fj-_j,0.0),1.0)
                    _pzb=_PZ[_j,_i]*(1-_u)*(1-_vv)+_PZ[_j,_i+1]*_u*(1-_vv)+_PZ[_j+1,_i]*(1-_u)*_vv+_PZ[_j+1,_i+1]*_u*_vv
                    _tb=_tt[_j,_i]*(1-_u)*(1-_vv)+_tt[_j,_i+1]*_u*(1-_vv)+_tt[_j+1,_i]*(1-_u)*_vv+_tt[_j+1,_i+1]*_u*_vv
                    if _tb>0.9 and _z>_pzb-0.0012: _v.co.z=float(_pzb-0.0012); _cl+=1   # tonjolan di bawah pelat diturunkan; di tepi pelat selisihnya kecil karena pelat mengikuti tinggi strip nyata
            _bm.to_mesh(_me); _bm.free(); _me.update(); _PLATE0[_n]=_nf0
            _N2=np.zeros(len(_me.loops)*3); _me.corner_normals.foreach_get('vector',_N2); _N2=_N2.reshape(-1,3)
            _k=_nl0
            for _j in range(_ny-1):
                for _i in range(_nx-1):
                    _cs4=[(_j,_i),(_j,_i+1),(_j+1,_i+1),(_j+1,_i)][::_wind]
                    for (_a,_b) in _cs4: _N2[_k]=_PN[_a,_b]; _k+=1
            _me.normals_split_custom_set(_N2.tolist()); _me.update()
            log('pelat kayu halus',_n,'grid',_nx,'x',_ny,'strip diratakan',_cl,'z pelat-F mm',round(float((_PZ-_FG).max()*1000),2))
names={o.name for o in bpy.data.objects if o.type=='MESH'}
for o in bpy.data.objects:
    if o.type=='MESH':
        bpy.context.view_layer.objects.active=o
        if o.mode!='OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
def strip(n): return re.sub(r'\.\d{3}$','',n)
canon={}
def _mx(o):
    M=np.array(o.matrix_world); v=np.zeros(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',v); return float((v.reshape(-1,3)@M[:3,:3].T+M[:3,3])[:,0].mean())
for n in names:
    if n.startswith('Kubus') or n.startswith('Jaring'): continue
    if abs(_mx(bpy.data.objects[n]))>1.6: continue   # klaster lain di file (x jauh di kiri) tidak dipakai
    canon[n]=strip(n)
for b in ('Sandaran_Belakang_Kiri_02','Handle_Kiri_00','Cupholder_Kiri_00'):
    for suf,side in (('.003','Kiri'),('.004','Kanan')):
        if b+suf in canon: canon[b+suf]=b.replace('Kiri',side)
if 'Handrest_Tengah_05.002' in canon: canon['Handrest_Tengah_05.002']='Handrest_Kanan_Tutup'   # tutup engsel armrest kanan luar (sebelumnya dibuang -> tampak berlubang)
canon['Footrest_Kiri_Bantalan.001']='Footrest_Kanan_Bantalan'; canon['Footrest_Kiri_Bantalan.002']='Footrest_Kiri_Bantalan'   # file baru: dua bantalan legrest (x>0 = kanan)
canon['Mesh_0.001']='Kursi_Kiri'; canon['Mesh_0.003']='Kursi_Kanan'
log('objek model',len(canon))
_ARMSRC=('Mesh_0','Mesh_0.002') if 'Mesh_0' in names else ('Silinder','Silinder.001')   # file terbaru: armrest = objek 'Silinder' (cakram sudah menyatu)
_ARMPAIRS=[x for x in [(_ARMSRC[0],'ArmrestBaru_Kiri'),(_ARMSRC[1],'ArmrestBaru_Kanan')]+([('Silinder.006','Armrest3_Kiri'),('Silinder.002','Armrest3_Kanan')] if _V3 else []) if x[0] in bpy.data.objects]
for _k,_nm in ((('Silinder','ArmrestBaru_Kiri_Silinder'),('Silinder.001','ArmrestBaru_Kanan_Silinder')) if _ARMSRC[0]=='Mesh_0' else ()):   # cakram bulat di panel armrest baru: ikut model baru saja
    if _k in canon: canon[_k]=_nm
# ---- armrest MODEL BARU (panel samping besar): Mesh_0 = kiri, Mesh_0.002 = kanan. Bagian biru muda -> hitam, ungu -> kayu (dipetakan setelah bahan digabung)
ARMBARU={}; _NONE_SLOTS={}
def _armcls(m):   # biru muda -> hitam, hijau (list yang ditandai user) -> putih, selain itu (ungu) -> kayu
    if m and m.name.startswith('Material_0'): return 'plastik_hitam'
    if m and m.use_nodes:
        _b=[n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED']
        if _b:
            _c=_b[0].inputs['Base Color'].default_value
            if _c[1]>_c[0]*1.15 and _c[1]>_c[2]*1.15: return 'armrest_list'
    return 'satinfinishwalnut'
for _k,_nm in _ARMPAIRS:
    if _k in canon:
        canon[_k]=_nm; ARMBARU[_nm]=[_armcls(m) for m in bpy.data.objects[_k].data.materials]; _NONE_SLOTS[_nm]=[m is None for m in bpy.data.objects[_k].data.materials]
# bahan bersufiks (.003/.004...) digabung ke satu bahan kanonik; dua kayu berbeda tetap dua
WOODS={}
# bahan CAD mentah (merah/biru/oranye terang) pada plat 30x30 & handle polos baru -> bahan situs yang sudah ada
NEWMAT={'defaultplastic.010':'tuas_merah','defaultplastic.011':'plastik_hitam','defaultplastic.012':'baja','defaultplastic.013':'plastik_hitam'}
def canon_mat(m):
    if m.name in NEWMAT: return NEWMAT[m.name]
    b=strip(m.name)
    if b=='satinfinishwalnut':
        WOODS.setdefault(m.name,len(WOODS)); return 'satinfinishwalnut' if WOODS[m.name]==0 else 'satinfinishwalnut.001'
    return b
cm={}
for m in list(bpy.data.materials):
    cm.setdefault(canon_mat(m),[]).append(m)
canonmat={}
for k,vs in cm.items():
    vs=sorted(vs,key=lambda m:m.name in NEWMAT)   # bahan asli situs jadi 'main'; bahan CAD yang dipetakan hanya digabung ke dalamnya
    main=vs[0]
    for o in vs[1:]: o.user_remap(main)
    canonmat[k]=main
for k,main in canonmat.items():
    for o in list(bpy.data.materials):
        if o is not main and o.name==k: o.name=k+'_x'
    main.name=k
_al=bpy.data.materials.new('armrest_list'); _al.use_nodes=True
_bb=[n for n in _al.node_tree.nodes if n.type=='BSDF_PRINCIPLED'][0]; _bb.inputs['Base Color'].default_value=(0.9,0.9,0.9,1); _bb.inputs['Metallic'].default_value=0; _bb.inputs['Roughness'].default_value=0.45; _al.diffuse_color=(0.9,0.9,0.9,1)
canonmat['armrest_list']=_al
for _k,_nm in _ARMPAIRS:
    if _nm in ARMBARU:
        _me=bpy.data.objects[_k].data
        for _i,_mn in enumerate(ARMBARU[_nm]): _me.materials[_i]=canonmat[_mn]
        # tutup bulat kecil di sisi dalam armrest (slot tanpa bahan = dulu tampil kayu): ubah jadi hitam (bukan cakram kayu di panel luar)
        if any(_NONE_SLOTS[_nm]):
            _ob=bpy.data.objects[_k]; _np=len(_me.polygons); _mi=np.zeros(_np,np.int32); _me.polygons.foreach_get('material_index',_mi)
            _cc=np.zeros(_np*3); _me.polygons.foreach_get('center',_cc); _Mw=np.array(_ob.matrix_world); _cc=_cc.reshape(-1,3)@_Mw[:3,:3].T+_Mw[:3,3]
            _bl=ARMBARU[_nm].index('plastik_hitam') if 'plastik_hitam' in ARMBARU[_nm] else None
            _nn0=[i for i,m0 in enumerate(_NONE_SLOTS[_nm]) if m0]
            _sel=np.isin(_mi,_nn0)&(np.abs(_cc[:,0]-0.03)<1.3)
            if _bl is not None and _sel.any():
                _mi[_sel]=_bl; _me.polygons.foreach_set('material_index',_mi); log('tutup armrest dihitamkan',_nm,int(_sel.sum()))
        # dua bidang kayu besar di panel luar (bentuk ikan atas & baji bawah) -> putih krom; cakram bulat & baki kayu di atas tetap kayu
        if any(_NONE_SLOTS[_nm]) and len(ARMBARU[_nm])>2 and ARMBARU[_nm][2]=='satinfinishwalnut':
            _kr=bpy.data.materials.new('armrest_krom'); _kr.use_nodes=True
            _kb=[x for x in _kr.node_tree.nodes if x.type=='BSDF_PRINCIPLED'][0]
            _kb.inputs['Base Color'].default_value=(0.93,0.93,0.93,1); _kb.inputs['Metallic'].default_value=0.4; _kb.inputs['Roughness'].default_value=0.22; _kr.diffuse_color=(0.93,0.93,0.93,1)
            _me.materials.append(_kr); _ki=len(_me.materials)-1
            _nr=np.zeros(_np*3); _me.polygons.foreach_get('normal',_nr); _nr=_nr.reshape(-1,3)@_Mw[:3,:3].T
            _sgn=-1.0 if _cc[:,0].mean()<0.03 else 1.0
            _s2=(_mi==2)&(np.abs(_cc[:,0]-0.03)>1.43)&(_nr[:,0]*_sgn>0.3)&(_cc[:,2]<1.25)
            _mi[_s2]=_ki; _me.polygons.foreach_set('material_index',_mi); log('panel kayu luar -> putih krom',_nm,int(_s2.sum()))
            # cakram bulat kayu di panel luar (komponen lepas kecil) -> putih solid
            _nv=len(_me.vertices); _ev=np.zeros(len(_me.edges)*2,np.int64); _me.edges.foreach_get('vertices',_ev); _ev=_ev.reshape(-1,2)
            _aa=np.concatenate([_ev[:,0],_ev[:,1]]); _bb2=np.concatenate([_ev[:,1],_ev[:,0]]); _oo=np.argsort(_aa,kind='stable'); _aa=_aa[_oo]; _bb2=_bb2[_oo].tolist(); _st=np.searchsorted(_aa,np.arange(_nv+1)).tolist()
            _vv=np.zeros(_nv*3); _me.vertices.foreach_get('co',_vv); _vv=_vv.reshape(-1,3)@_Mw[:3,:3].T+_Mw[:3,3]
            _cand=np.nonzero((np.abs(_vv[:,0]-0.04)>1.40)&(np.abs(_vv[:,0]-0.04)<1.56)&(np.hypot(_vv[:,1]+1.714,_vv[:,2]-0.995)<0.13))[0].tolist()
            _seen=set(); _small=set()
            for _v0 in _cand:
                if _v0 in _seen: continue
                _comp={_v0}; _stk=[_v0]; _big=False
                while _stk:
                    _v=_stk.pop()
                    for _w in _bb2[_st[_v]:_st[_v+1]]:
                        if _w not in _comp: _comp.add(_w); _stk.append(_w)
                    if len(_comp)>300: _big=True; break
                _seen|=_comp
                if not _big: _small|=_comp
            if _small:
                _mv=np.zeros(_nv,np.int32); _mv[list(_small)]=1
                _lv=np.zeros(len(_me.loops),np.int64); _me.loops.foreach_get('vertex_index',_lv)
                _ls=np.zeros(_np,np.int64); _me.polygons.foreach_get('loop_start',_ls)
                _fin=np.minimum.reduceat(_mv[_lv],_ls)==1
                _me.materials.append(canonmat['armrest_list']); _wi=len(_me.materials)-1
                _mi[_fin]=_wi; _me.polygons.foreach_set('material_index',_mi); log('cakram kayu -> putih solid',_nm,int(_fin.sum()),len(_small))
def W(o):
    M=np.array(o.matrix_world); v=np.zeros(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',v); return v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
def setW(o,w):
    o.parent=None; o.matrix_world.identity()
    o.data.vertices.foreach_set('co',w.ravel()); o.data.update()
keep=[]
for k,v in canon.items():
    o=bpy.data.objects[k]; w=W(o); w[:,0]+=DX
    if v.startswith('ArmrestBaru_') or v.startswith('Armrest3_'): w[:,0]+=(-1 if v.endswith('Kiri') else 1)*float(os.environ.get('ARMOUT','0.03'))   # armrest baru digeser keluar sedikit agar tidak tumpang tindih dengan kursi
    setW(o,w); keep.append(o)
# ---- plat samping kursi kanan (30x30) diturunkan seperti foto referensi; handle polos (menempel di plat) ikut turun supaya tetap tersambung
PLATE_DZ=float(os.environ.get('PLATE_DZ','0'))
for _k,_v in list(canon.items()):
    if _v in ('30 X 30--SEAT PLATE-1','HANDLE POLOS-1') and _k in bpy.data.objects and PLATE_DZ:
        _o=bpy.data.objects[_k]; _w=np.zeros(len(_o.data.vertices)*3); _o.data.vertices.foreach_get('co',_w); _w=_w.reshape(-1,3); _w[:,2]-=PLATE_DZ
        _o.data.vertices.foreach_set('co',_w.ravel()); _o.data.update(); log('turun',_v,PLATE_DZ)
# ---- armrest versi 3 (Ambassador 2) = Ambassador 1 (versi 2) hanya lubang cup tertutup: pembagian bahan (kayu/hitam/putih) di bagian atas disalin dari versi 2 (face terdekat), tutup cup = kayu
from mathutils import kdtree
_KEY={_n:_k for _k,_n in _ARMPAIRS}
def _fc(o):
    me=o.data; n=len(me.polygons); c=np.zeros(n*3); me.polygons.foreach_get('center',c); m=np.zeros(n,np.int32); me.polygons.foreach_get('material_index',m); return c.reshape(-1,3),m
for _k,_nm in _ARMPAIRS:
    if _k not in _V3LIDS: continue
    if _nm.replace('Armrest3_','ArmrestBaru_') not in _KEY: continue
    _src=bpy.data.objects[_KEY[_nm.replace('Armrest3_','ArmrestBaru_')]]; _o=bpy.data.objects[_k]; _me=_o.data
    _cs,_ms=_fc(_src); _cd,_md=_fc(_o); _sn=[m.name if m else '' for m in _src.data.materials]
    _dn=[m.name if m else '' for m in _me.materials]
    _ix=np.nonzero(_cs[:,2]>1.25)[0]; _kd=kdtree.KDTree(len(_ix))
    for _t,_i in enumerate(_ix): _kd.insert(tuple(_cs[_i]),_t)
    _kd.balance()
    _newmi=_md.copy(); _cnt=0
    for _f in np.nonzero(_cd[:,2]>1.30)[0]:
        _co,_t,_dist=_kd.find(tuple(_cd[_f]))
        if _dist>0.03: continue
        _nmx=_sn[_ms[_ix[_t]]]
        if _nmx not in _dn:
            _me.materials.append(_src.data.materials[_ms[_ix[_t]]]); _dn.append(_nmx)
        _newmi[_f]=_dn.index(_nmx); _cnt+=1
    _wi=[i for i,x in enumerate(_dn) if x.startswith('satinfinishwalnut')][0]
    _dxo=(-1 if _nm.endswith('Kiri') else 1)*float(os.environ.get('ARMOUT','0.03'))
    _in=np.zeros(len(_cd),bool)
    for (_cx,_cy,_a,_b) in _V3LIDS[_k]:
        _in|=(((_cd[:,0]-_cx-_dxo)/(_a+0.008))**2+((_cd[:,1]-_cy)/(_b+0.008))**2<1)&(_cd[:,2]>1.36)
    # tutup cup: kayu hanya di dalam lebar strip kayu versi 2 (batas kiri-kanan strip diambil dari versi 2 di ketinggian y yang sama), di luarnya hitam -> tepi bersih seperti Ambassador 1
    _bi=[i for i,x in enumerate(_dn) if x.startswith('plastik_hitam')][0]
    _wsrc=np.array([x.startswith('satinfinishwalnut') for x in _sn])[_ms]
    _pd=np.zeros(len(_me.polygons)*3); _me.polygons.foreach_get('normal',_pd); _pd=_pd.reshape(-1,3)
    for (_cx,_cy,_a,_b) in _V3LIDS[_k]:
        _band=_wsrc&(_cs[:,2]>1.42)&(np.abs(_cs[:,1]-_cy)<_b+0.04)
        _xlo,_xhi=np.percentile(_cs[_band,0],[0.5,99.5])
        _sel=(((_cd[:,0]-_cx-_dxo)/(_a+0.02))**2+((_cd[:,1]-_cy)/(_b+0.02))**2<1)&(_cd[:,2]>1.36)&(np.abs(_pd[:,2])>0.5)
        _newmi[_sel&(_cd[:,0]>=_xlo)&(_cd[:,0]<=_xhi)]=_wi; _newmi[_sel&((_cd[:,0]<_xlo)|(_cd[:,0]>_xhi))]=_bi
        log('batas strip kayu',_nm,round(float(_xlo),3),round(float(_xhi),3))
    for _si,_sm in enumerate(_me.materials):   # bahan krom/logam versi 3 = bahan yang sama dengan Ambassador 1
        if _sm and _sm.name.startswith('armrest_krom'):
            _rk=[m for m in _src.data.materials if m and m.name.startswith('armrest_krom')]
            if _rk: _me.materials[_si]=_rk[0]
    if _k in _PLATE0:
        _pf=np.arange(len(_cd))>=_PLATE0[_k]; _newmi[_pf&(_cd[:,0]>=_xlo)&(_cd[:,0]<=_xhi)]=_wi; _newmi[_pf&((_cd[:,0]<_xlo)|(_cd[:,0]>_xhi))]=_bi
        if _k in _PLATE_RND:   # di luar lengkung ujung depan pelat -> hitam (menutup sudut siku strip kayu asli di bawahnya)
            _cx0,_ylo0,_HX0,_RC0,_yc0=_PLATE_RND[_k]
            _qx=np.abs(_cd[:,0]-_cx0-_dxo)-(_HX0-_RC0); _qy=np.abs(_cd[:,1]-_yc0)-(5.0-_RC0)
            _dd=np.hypot(np.maximum(_qx,0),np.maximum(_qy,0))+np.minimum(np.maximum(_qx,_qy),0)-_RC0
            _newmi[_pf&(_dd>0)&(_cd[:,1]<_ylo0+_RC0+0.01)]=_bi
    _me.polygons.foreach_set('material_index',_newmi); _me.update()
    log('versi 3 disamakan dgn versi 2:',_nm,'face disalin',_cnt,'tutup cup kayu',int(_in.sum()))
# ---- motif kayu armrest baru: UV Meshy bagian ungu tidak memetakan tekstur kayu (tampak polos) -> proyeksi bidang dari samping (y,z), serat memanjang horizontal
for _nm,_cl in ARMBARU.items():
    _o=bpy.data.objects.get({_n2:_k2 for _k2,_n2 in _ARMPAIRS}[_nm])
    if _o is None or not _o.data.uv_layers: continue
    _me=_o.data; _uv=_me.uv_layers.active; _wi={i for i,c in enumerate(_cl) if c=='satinfinishwalnut'}
    _w=W(_o); _lv=np.zeros(len(_me.loops),dtype=np.int64); _me.loops.foreach_get('vertex_index',_lv)
    _pm=np.zeros(len(_me.polygons),dtype=np.int32); _me.polygons.foreach_get('material_index',_pm)
    _lc=np.zeros(len(_me.polygons),dtype=np.int32); _me.polygons.foreach_get('loop_total',_lc); _ls=np.zeros(len(_me.polygons),dtype=np.int32); _me.polygons.foreach_get('loop_start',_ls)
    _uvs=np.zeros(len(_me.loops)*2); _uv.data.foreach_get('uv',_uvs); _uvs=_uvs.reshape(-1,2)
    _sel=np.zeros(len(_me.loops),bool)
    for _i in np.nonzero(np.isin(_pm,list(_wi)))[0]: _sel[_ls[_i]:_ls[_i]+_lc[_i]]=True
    _q=_w[_lv]; _uvs[_sel]=np.stack([_q[_sel,1]*3.0,_q[_sel,2]*3.0],1)
    _pn=np.zeros(len(_me.polygons)*3); _me.polygons.foreach_get('normal',_pn); _pnz=np.abs(_pn.reshape(-1,3)[:,2])>0.6   # permukaan atas: proyeksi dari atas (y,x) supaya serat kayu terlihat
    _pl=np.repeat(_pnz,_lc); _tp=_sel&_pl; _uvs[_tp]=np.stack([_q[_tp,1]*3.0,_q[_tp,0]*3.0],1)
    _uv.data.foreach_set('uv',_uvs.ravel()); log('UV kayu armrest',_nm,int(_sel.sum()))
_ks={o.name for o in keep}
for o in list(bpy.data.objects):
    if o.name not in _ks: bpy.data.objects.remove(o,do_unlink=True)
# ---- bahan kulit bertekstur baru
for nm in ('leather_main','leather_pattern','leather_accent','leather_stitch'):
    if nm in bpy.data.materials: bpy.data.materials[nm].name='old_'+nm
tint=bpy.data.images.load(P+'_tmp_tex/base2048.jpg'); tint.colorspace_settings.name='sRGB'   # albedo asli (warna bawaan = seperti di Blender); tint-base abu-abu dimuat terpisah oleh situs
nrm=bpy.data.images.load(P+'_tmp_tex/normal2048.jpg'); nrm.colorspace_settings.name='Non-Color'
def leather(nm):
    m=bpy.data.materials.new(nm); m.use_nodes=True; nt=m.node_tree
    b=[n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'][0]
    t=nt.nodes.new('ShaderNodeTexImage'); t.image=tint
    n2=nt.nodes.new('ShaderNodeTexImage'); n2.image=nrm
    nm_=nt.nodes.new('ShaderNodeNormalMap')
    nt.links.new(t.outputs['Color'],b.inputs['Base Color']); nt.links.new(n2.outputs['Color'],nm_.inputs['Color']); nt.links.new(nm_.outputs['Normal'],b.inputs['Normal'])
    b.inputs['Metallic'].default_value=0; b.inputs['Roughness'].default_value=float(os.environ.get('LROUGH','0.85'))
    m.diffuse_color=(0.2,0.2,0.2,1); return m
LM={nm:leather(nm) for nm in ('leather_main','leather_pattern','leather_accent')}
# logam (tutup engsel armrest ber-logo, dll.): situs tanpa peta lingkungan -> logam penuh tampak hitam; turunkan metalik agar terlihat abu perak seperti di Blender
for _n,_mv in (('baja',0.25),('aluminium',0.25)):
    _m=canonmat.get(_n)
    if _m is not None and _m.use_nodes:
        for _b in [x for x in _m.node_tree.nodes if x.type=='BSDF_PRINCIPLED']: _b.inputs['Metallic'].default_value=_mv
CL=np.load(P+'_tmp_tex/classmap.npy'); H=CL.shape[0]; FL=json.load(open(P+'_tmp_tex/flatuv2.json'))
# ---- badan kursi baru: decimate + kelas per-face dari peta kelas tekstur
from mathutils import kdtree
for k in ('Mesh_0.001','Mesh_0.003'):
    o=bpy.data.objects[k]; nn=canon[k]; o.name=nn; o.data.name=nn
    bpy.context.view_layer.objects.active=o
    n0=len(o.data.polygons)
    # kelas per-face = 3 material yang dipisah user di Blender (Master kursi / Bahan / List -> main / pattern / accent)
    mi0=np.zeros(n0,dtype=np.int32); o.data.polygons.foreach_get('material_index',mi0)
    c0=np.zeros(n0*3); o.data.polygons.foreach_get('center',c0); c0=c0.reshape(-1,3)
    if not RAW:
        md=o.modifiers.new('dec','DECIMATE'); md.ratio=DEC; md.delimit={'UV'}
        bpy.ops.object.modifier_apply(modifier='dec')
    me=o.data
    while len(me.color_attributes): me.color_attributes.remove(me.color_attributes[0])
    n1=len(me.polygons); c1=np.zeros(n1*3); me.polygons.foreach_get('center',c1); c1=c1.reshape(-1,3)
    if RAW: fc=mi0.copy()
    else:
        kd=kdtree.KDTree(n0)
        for i in range(n0): kd.insert(c0[i],i)
        kd.balance()
        fc=np.array([mi0[kd.find(c1[i])[1]] for i in range(n1)],dtype=np.int32)
        # buang pulau kecil (face nyasar berbeda material di tengah panel): komponen < MINF face dilebur ke kelas mayoritas yang mengelilinginya
        _bm=bmesh.new(); _bm.from_mesh(me); _bm.faces.ensure_lookup_table()
        adj=[[f2.index for e in f.edges for f2 in e.link_faces if f2 is not f] for f in _bm.faces]; _bm.free()
        MINF=int(os.environ.get('MINF','400'))
        for _ in range(3):
            seen=np.zeros(n1,bool); changed=0
            for st0 in range(n1):
                if seen[st0]: continue
                cl=fc[st0]; comp=[st0]; seen[st0]=True; q=[st0]
                while q:
                    u=q.pop()
                    for w2 in adj[u]:
                        if not seen[w2] and fc[w2]==cl: seen[w2]=True; comp.append(w2); q.append(w2)
                if len(comp)<MINF:
                    cs=set(comp); bc=np.zeros(3,int)
                    for u in comp:
                        for w2 in adj[u]:
                            if w2 not in cs: bc[fc[w2]]+=1
                    if bc.sum(): 
                        for u in comp: fc[u]=bc.argmax()
                        changed+=1
            log('pulau kecil dilebur',changed)
            if not changed: break
        # permukaan atas dudukan bagian belakang (di bawah tepi cangkang) ikut warna motif berlian, sampai batas bawah
        _cc=np.zeros(n1*3); me.polygons.foreach_get('center',_cc); _cc=_cc.reshape(-1,3)
        _nn=np.zeros(n1*3); me.polygons.foreach_get('normal',_nn); _nn=_nn.reshape(-1,3)
        _px=np.array([_cc[:,0].min(),_cc[:,0].max()]); _sg=1 if _cc[:,0].mean()>0 else -1
        _lo,_hi=(_px[0]+0.12,_px[1]-0.10) if _sg>0 else (_px[0]+0.10,_px[1]-0.12)
        _rm=(fc==0)&(_nn[:,2]>0.45)&(_cc[:,1]>-1.1)&(_cc[:,2]>0.8)&(_cc[:,2]<1.02)&(_cc[:,0]>_lo)&(_cc[:,0]<_hi)
        fc[_rm]=1; log('dudukan belakang -> motif',int(_rm.sum()))
    me.materials.clear()
    for nm in ('leather_main','leather_pattern','leather_accent'): me.materials.append(LM[nm])
    me.polygons.foreach_set('material_index',fc)
    for p in me.polygons: p.use_smooth=True
    log('seat',nn,n0,'->',len(me.polygons),np.bincount(fc,minlength=3).tolist())
# ---- nama objek kanonik + bahan kulit baru untuk bantalan legrest
for o in keep:
    if o.name.startswith('Kursi_'): continue
    nn=canon[o.name]
    for i,sl in enumerate(o.material_slots):
        t=sl.material
        if t is not None and t.name in LM: o.data.materials[i]=LM[t.name]
        elif t is not None and t.name.startswith('old_'): o.data.materials[i]=LM[t.name[4:]]
    o.name=nn; o.data.name=nn
# ---- jaring yang oleh user sudah digabung ke cangkang -> pisah jadi objek sendiri (Jaring_<sisi>_Bingkai/Karet/Net) supaya tetap bisa dilepas
NETN={'net_frame':'Bingkai','net_band':'Karet','net_mesh':'Net'}
for side in ('Kiri','Kanan'):
    sh=bpy.data.objects['Sandaran_Belakang_%s_02'%side]
    for idx,sl in enumerate(list(sh.material_slots)):
        base=sl.material.name if sl.material else ''
        if base not in NETN: continue
        d=sh.copy(); d.data=sh.data.copy(); bpy.context.scene.collection.objects.link(d)
        bm=bmesh.new(); bm.from_mesh(d.data)
        bmesh.ops.delete(bm,geom=[f for f in bm.faces if f.material_index!=idx],context='FACES')
        bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS')
        bm.to_mesh(d.data); bm.free()
        d.name='Jaring_%s_%s'%(side,NETN[base]); d.data.name=d.name
        me=d.data; me.materials.clear(); me.materials.append(sl.material)
        if NETN[base]=='Net':   # UV planar dalam meter (tekstur jaring di situs berulang tiap 0,028 m)
            for u in list(me.uv_layers): me.uv_layers.remove(u)
            uv=me.uv_layers.new(name='UVMap'); li=np.zeros(len(me.loops),dtype=np.int32); me.loops.foreach_get('vertex_index',li)
            w=W(d)[li]; uv.data.foreach_set('uv',np.stack([w[:,0],w[:,2]],1).ravel())
        keep.append(d)
    bm=bmesh.new(); bm.from_mesh(sh.data)
    bmesh.ops.delete(bm,geom=[f for f in bm.faces if f.material_index!=0],context='FACES')
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS')
    bm.to_mesh(sh.data); bm.free()
    sh.data.materials.clear(); sh.data.materials.append(canonmat['plastik_hitam'])
for nn in ('Footrest_Kiri_Bantalan','Footrest_Kanan_Bantalan'):
    o=bpy.data.objects[nn]; me=o.data
    for u in list(me.uv_layers): me.uv_layers.remove(u)
    uv=me.uv_layers.new(name='UVMap')
    w=W(o); li=np.zeros(len(me.loops),dtype=np.int32); me.loops.foreach_get('vertex_index',li)
    cnt=np.zeros(len(me.polygons),dtype=np.int32); me.polygons.foreach_get('loop_total',cnt)
    pm=np.zeros(len(me.polygons),dtype=np.int32); me.polygons.foreach_get('material_index',pm)
    lc=np.repeat(pm,cnt)   # kelas per loop (0 utama, 1 motif, 2 list) -> tambalan datar warna asli kelas itu
    names_=[m.name if m else '' for m in me.materials]
    cls=np.array([{'leather_main':0,'leather_pattern':1,'leather_accent':2}.get(names_[i],0) for i in range(len(names_))])[lc]
    p=w[li][:,:2]; mn=w[:,:2].min(0); mx=w[:,:2].max(0); q=(p-mn)/(mx-mn)-0.5
    u=np.zeros(len(li)); v=np.zeros(len(li))
    for c in range(3):
        pc=FL['patches'][str(c)]; S=0.7*pc['w']/H; m=cls==c
        u[m]=(pc['x']+0.5)/H+q[m,0]*S; v[m]=1-(pc['y']+0.5)/H+q[m,1]*S
    uv.data.foreach_set('uv',np.stack([u,v],1).ravel())
# ---- perbaikan yang sudah disepakati sebelumnya (diterapkan ulang pada geometri klaster 2)
blk=canonmat['plastik_hitam']; alu=canonmat['aluminium']
# ---- putih krom metalik: (A) baji hitam tepat di bawah bantalan armrest versi 1 (dipotong bersih dgn bidang, tepi tidak bergerigi), (B) cangkang bawah armrest kiri (bahan aluminium)
_kp=alu   # warna A = warna B (aluminium krom, sama dengan cangkang bawah)
# punggung armrest versi 1: lis kayu di belakang lengan memakai kayu berbeda (.001, tampak pucat) -> samakan dengan kayu bantalan
for _n in ('Handrest_Kiri_02','Handrest_Tengah_02','Handrest_Kanan_04'):
    if _n not in bpy.data.objects: continue
    _me=bpy.data.objects[_n].data
    for _i,_m in enumerate(_me.materials):
        if _m and _m.name=='satinfinishwalnut.001': _me.materials[_i]=canonmat['satinfinishwalnut']; log('lis punggung armrest -> kayu bantalan',_n,_i)
def _cent(o):
    me=o.data; w=W(o)
    lp=np.zeros(len(me.loops),dtype=np.int64); me.loops.foreach_get('vertex_index',lp)
    st=np.zeros(len(me.polygons),dtype=np.int64); me.polygons.foreach_get('loop_start',st)
    tt=np.zeros(len(me.polygons),dtype=np.int64); me.polygons.foreach_get('loop_total',tt)
    mi=np.zeros(len(me.polygons),dtype=np.int64); me.polygons.foreach_get('material_index',mi)
    return np.array([w[lp[a:a+t]].mean(0) for a,t in zip(st,tt)]),mi
_WL,_WD,_WS=0.36,0.17,0.19/0.30
_WZ=0.10   # baji krom tidak turun lebih dari ini di bawah bantalan (hilangkan lajur krom di tiang)
for _n in ('Handrest_Kiri_02','Handrest_Tengah_02','Handrest_Kanan_04'):
    if _n not in bpy.data.objects: continue
    _o=bpy.data.objects[_n]; _me=_o.data
    _c,_mi=_cent(_o); _nm=[m.name if m else '' for m in _me.materials]
    _wal=np.isin(_mi,[i for i,x in enumerate(_nm) if 'walnut' in x])&(_c[:,2]>1.38)
    _y1=float(_c[_wal,1].max()); _zb=float(_c[_wal,2].min())
    _bm=bmesh.new(); _bm.from_mesh(_me)
    _g=_bm.verts[:]+_bm.edges[:]+_bm.faces[:]
    bmesh.ops.bisect_plane(_bm,geom=_g,dist=1e-6,plane_co=(0,_y1-_WL,0),plane_no=(0,1,0))
    _g=_bm.verts[:]+_bm.edges[:]+_bm.faces[:]
    bmesh.ops.bisect_plane(_bm,geom=_g,dist=1e-6,plane_co=(0,_y1,_zb-_WD),plane_no=(0,_WS,1))
    _g=_bm.verts[:]+_bm.edges[:]+_bm.faces[:]
    bmesh.ops.bisect_plane(_bm,geom=_g,dist=1e-6,plane_co=(0,0,_zb-_WZ),plane_no=(0,0,1))   # potong lajur tipis di sisi belakang tiang
    _bm.to_mesh(_me); _bm.free(); _me.update()
    _c,_mi=_cent(_o); _nm=[m.name if m else '' for m in _me.materials]
    _bk=np.isin(_mi,[i for i,x in enumerate(_nm) if x.startswith('plastik_hitam')])
    _s=_bk&(_c[:,1]>_y1-_WL)&(_c[:,2]+_WS*(_c[:,1]-_y1)-(_zb-_WD)>0)&(_c[:,2]>_zb-_WZ)
    _me.materials.append(_kp); _mi[_s]=len(_me.materials)-1
    _me.polygons.foreach_set('material_index',_mi); _me.update()
    log('baji -> aluminium',_n,int(_s.sum()))
for m in bpy.data.materials:
    if m.name.startswith('plastik_hitam') and m.use_nodes:
        b=[n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'][0]
        b.inputs['Base Color'].default_value=(0.025,0.025,0.028,1); b.inputs['Metallic'].default_value=0; b.inputs['Roughness'].default_value=0.5
        m.diffuse_color=(0.025,0.025,0.028,1)
for n in ('Rangka_Kaki_00','Rangka_Kaki_02','Rangka_Kaki_03','Rangka_Kaki_04'):
    o=bpy.data.objects[n]; o.data.materials.clear(); o.data.materials.append(blk)
for n in ('Handrest_Kanan_05','Handrest_Kiri_07','Handrest_Tengah_03'):   # penutup segitiga di bawah bantalan armrest (3 armrest): perak sesuai permintaan user
    if n not in bpy.data.objects: continue
    o=bpy.data.objects[n]; o.data.materials.clear(); o.data.materials.append(alu)
# ujung armrest tengah: potong ujung penutup perak (Handrest_Tengah_03) agar tidak menjorok keluar dari badan hitam (Handrest_Tengah_01)
if 'Handrest_Tengah_03' in bpy.data.objects and 'Handrest_Tengah_01' in bpy.data.objects:
    _r=bpy.data.objects['Handrest_Tengah_03']; _g=bpy.data.objects['Handrest_Tengah_01']
    _wr=W(_r); _wg=W(_g); _zl,_zh=_wr[:,2].min()-0.01,_wr[:,2].max()+0.01
    _ye=_wg[(_wg[:,2]>_zl)&(_wg[:,2]<_zh),1].min()+0.04; log('ujung tengah y',_ye,_wr[:,1].min())
    _wr[:,1]=np.maximum(_wr[:,1],_ye); setW(_r,_wr)
SH=0.12
for n in ('Footrest_Kanan_Rangka','Footrest_Kiri_Rangka'):
    o=bpy.data.objects[n]; me=o.data; w=W(o)
    aluidx=[i for i,m in enumerate(me.materials) if m and m.name.startswith('aluminium')]
    pm=np.zeros(len(me.polygons),dtype=np.int32); me.polygons.foreach_get('material_index',pm)
    cnt=np.zeros(len(me.polygons),dtype=np.int32); me.polygons.foreach_get('loop_total',cnt)
    li=np.zeros(len(me.loops),dtype=np.int32); me.loops.foreach_get('vertex_index',li)
    vm=np.full(len(w),-1,dtype=np.int32); vm[li]=np.repeat(pm,cnt)
    log('DBG',n,[m.name if m else None for m in me.materials],aluidx,np.bincount(pm).tolist(),w[:,0].min(),w[:,0].max(),int(np.isin(vm,aluidx).sum()))
    q=w[np.isin(vm,aluidx)]; q=q[(q[:,0]>w[:,0].mean()-0.2)]
    xc=np.median(q[:,0]); q=q[np.abs(q[:,0]-xc)<0.04]
    c=q.mean(0); a=np.linalg.svd(q-c,full_matrices=False)[2][0]
    if a[2]<0: a=-a
    d=w-c; tt=d@a; perp=np.linalg.norm(d-np.outer(tt,a),axis=1)
    near=(perp<0.032)&(np.abs(w[:,0]-xc)<0.045)
    tr=tt[np.isin(vm,aluidx)&near]; lo,hi=tr.min()-0.18,tr.max()+0.14
    pis=near&(tt>lo)&(tt<hi); log('piston',n,int(pis.sum()))
    w[:,2]+=SH; c2=c.copy(); c2[2]+=SH
    u=np.clip((w[:,2]-0.55)/(0.78-0.55),0,1); u=u*u*(3-2*u); wp=w[pis].copy(); w[:,2]-=SH*u
    L=c2+a*lo; T=c2+a*hi; T2=T.copy(); T2[2]-=SH
    v1=(T-L)/np.linalg.norm(T-L); v2_=(T2-L)/np.linalg.norm(T2-L)
    ax=np.cross(v1,v2_); sn=np.linalg.norm(ax); cs=float(v1@v2_); ax/=sn
    K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); R=np.eye(3)+sn*K+(1-cs)*K@K
    w[pis]=(wp-L)@R.T+L
    me.vertices.foreach_set('co',w.ravel()); me.update()
def slab(name,x0,x1,y0,y1,z0,z1):
    bm=bmesh.new(); bmesh.ops.create_cube(bm,size=1.0)
    for v in bm.verts:
        v.co.x=x0 if v.co.x<0 else x1; v.co.y=y0 if v.co.y<0 else y1; v.co.z=z0 if v.co.z<0 else z1
    bmesh.ops.bevel(bm,geom=bm.edges[:],offset=0.01,segments=2,affect='EDGES')
    me=bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o); me.materials.append(blk)
    for p in me.polygons: p.use_smooth=True
    keep.append(o)
# (dihapus atas permintaan user: kotak pelat di bawah kursi) slab('Rangka_Dudukan_Kiri',-1.145,-0.045,-1.80,-0.76,0.571,0.60)
# slab('Rangka_Dudukan_Kanan',0.215,1.235,-1.80,-0.76,0.571,0.60)
# alas hitam tepat di belakang jaring (seukuran jaring): menutupi dudukan bulat di sudut-sudutnya; cangkang tetap seperti file Blender
for side in ('Kiri','Kanan'):
    nt=bpy.data.objects['Jaring_%s_Net'%side]
    d=nt.copy(); d.data=nt.data.copy(); bpy.context.scene.collection.objects.link(d); d.name='Jaring_%s_Alas'%side; d.data.name=d.name
    d.data.materials.clear(); d.data.materials.append(blk)
    for u in list(d.data.uv_layers): d.data.uv_layers.remove(u)
    wd=W(d); wd[:,1]+=0.0; wd[:,1]-=float(os.environ.get('ALAS_DY','0.006')); setW(d,wd); keep.append(d)
# ---- rapikan duri/serpihan kulit scan di sudut tepi cangkang sandaran (sisi +x tiap kursi, z~1.6-1.95) yang menembus & menutupi tepi cangkang
def _despike(name,x0,x1,z0,z1,it=25):
    o=bpy.data.objects[name]; bm=bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table()
    sel=[v for v in bm.verts if x0<=v.co.x<=x1 and z0<=v.co.z<=z1 and -0.75<=v.co.y<=-0.02]
    log('despike',name,len(sel))
    for _ in range(it):
        new={}
        for v in sel:
            ns=[e.other_vert(v).co for e in v.link_edges]
            if ns:
                a=sum(ns,type(v.co)((0,0,0)))/len(ns)
                tx=min(1,(v.co.x-x0)/0.02,(x1-v.co.x)/0.02); tz=min(1,(v.co.z-z0)/0.04,(z1-v.co.z)/0.04); w=max(0,min(tx,tz))*0.6
                new[v]=v.co*(1-w)+a*w
        for v,c in new.items(): v.co=c
    bm.to_mesh(o.data); bm.free()
_despike('Kursi_Kiri',-0.12,0.0,1.70,1.85,10); _despike('Kursi_Kanan',1.18,1.40,1.70,1.85,10)
# ---- cangkang belakang: ujung bibir bawah di sudut depan sisi luar menjorok seperti "lidah" hitam -> ditekan mundur dan dilengkungkan mulus (memudar ke atas sampai z=0.93)
def _tidy_lip(name,mirror,x0=1.21,Y0=-0.55,K=0.3,zt=0.93,FZ=0.10):
    o=bpy.data.objects[name]; me=o.data; NV=len(me.vertices)
    co=W(o); sm=lambda u:u*u*(3-2*u)
    xx=(0.049-co[:,0]) if mirror else co[:,0]   # kiri = cermin kanan terhadap x=0.0245
    w=sm(np.clip((xx-x0)/0.05,0,1))*sm(np.clip((zt-co[:,2])/FZ,0,1))*(co[:,1]<Y0)
    c2=co.copy(); c2[:,1]=co[:,1]+(Y0+(co[:,1]-Y0)*K-co[:,1])*w
    me.vertices.foreach_set('co',c2.ravel()); me.update(); log('tidy_lip',name,int((w>0).sum()),float(np.abs(c2-co).max()))
_tidy_lip('Sandaran_Belakang_Kanan_02',False); _tidy_lip('Sandaran_Belakang_Kiri_02',True)
# ---- cekungan kulit di sekeliling tepi atas/samping cangkang sandaran: kulit di luar kontur cangkang ditarik rata ke bibir cangkang
def _rimfill(kname,sname,x0,x1,z0,z1,R=0.09,MAXPULL=0.09,SINK=0.014,ST=0.005,SMR=0.14,SMIT=40,NR=0.26,NIT=300):
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector, kdtree
    dg=bpy.context.evaluated_depsgraph_get()
    sh=BVHTree.FromObject(bpy.data.objects[sname].evaluated_get(dg),dg)
    xs=np.arange(x0,x1,ST); zs=np.arange(z0,z1,ST); Y=np.full((len(zs),len(xs)),np.nan)
    for i,z in enumerate(zs):
        for j,x in enumerate(xs):
            r=sh.ray_cast(Vector((x,2.0,z)),Vector((0,-1,0)))
            if r[0] is not None: Y[i,j]=r[0].y
    M=~np.isnan(Y); Pm=np.pad(M,1,constant_values=False)
    nb=Pm[:-2,1:-1]&Pm[2:,1:-1]&Pm[1:-1,:-2]&Pm[1:-1,2:]
    B=M&~nb
    bi,bj=np.nonzero(B); log('rimfill',kname,'bibir',len(bi))
    kd=kdtree.KDTree(len(bi))
    for n,(i,j) in enumerate(zip(bi,bj)): kd.insert((xs[j],zs[i],0),n)
    kd.balance()
    o=bpy.data.objects[kname]; me=o.data; n=0
    # (1) haluskan tonjolan/lengkungan kulit di pita sekitar tepi cangkang (di luar kontur): Laplacian berbobot, bagian di bawah cangkang tetap sebagai jangkar
    NV=len(me.vertices); co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    wv=np.zeros(NV)
    for k_ in np.nonzero((co[:,0]>=x0)&(co[:,0]<x1)&(co[:,2]>=z0)&(co[:,2]<z1))[0]:
        c=co[k_]; i=int(round((c[2]-z0)/ST)); j=int(round((c[0]-x0)/ST))
        if i<0 or j<0 or i>=len(zs) or j>=len(xs) or M[i,j]: continue
        d=kd.find((c[0],c[2],0))[2]
        if d<=SMR: t=d/SMR; wv[k_]=1-t*t*(3-2*t) if d>0.02 else 1.0
    cnt=np.bincount(ed.ravel(),minlength=NV).astype(float); cnt[cnt==0]=1
    for _ in range(SMIT):
        ns=np.zeros_like(co); np.add.at(ns,ed[:,0],co[ed[:,1]]); np.add.at(ns,ed[:,1],co[ed[:,0]])
        co=co+(wv*0.5)[:,None]*(ns/cnt[:,None]-co)
    me.vertices.foreach_set('co',co.ravel()); me.update(); log('rimfill haluskan',kname,int((wv>0).sum()))
    for v in me.vertices:
        c=v.co
        if not (x0<=c.x<x1 and z0<=c.z<z1): continue
        i=int(round((c.z-z0)/ST)); j=int(round((c.x-x0)/ST))
        if i<0 or j<0 or i>=len(zs) or j>=len(xs): continue
        ins=bool(M[i,j])
        if ins and c.y>Y[i,j]-0.004: c.y=Y[i,j]-0.004; n+=1   # serpihan kulit yang menembus/menonjol keluar permukaan cangkang ditekan ke bawah
        co,idx,d=kd.find((c.x,c.z,0))
        if d>(0.06 if ins else R): continue
        yr=Y[bi[idx],bj[idx]]-SINK
        if yr-c.y<=0 or yr-c.y>MAXPULL: continue
        t=d/R; w=1.0 if ins else 1-t*t*(3-2*t)
        c.y=c.y+(yr-c.y)*w; n+=1
    me.update(); log('rimfill',kname,'verts',n)
    # (3) normal permukaan dihaluskan di pita tepi cangkang (kerutan hasil scan tak lagi tampak sebagai pita-pita bayangan); geometri tidak diubah
    co=np.zeros(len(me.vertices)*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    nm=np.zeros(len(me.vertices)*3); me.vertices.foreach_get('normal',nm); nm=nm.reshape(-1,3).copy()
    wn=np.zeros(len(co))
    for k_ in np.nonzero((co[:,0]>=x0)&(co[:,0]<x1)&(co[:,2]>=z0)&(co[:,2]<z1))[0]:
        c=co[k_]; i=int(round((c[2]-z0)/ST)); j=int(round((c[0]-x0)/ST))
        if i<0 or j<0 or i>=len(zs) or j>=len(xs) or M[i,j]: continue
        rco,_ri,d=kd.find((c[0],c[2],0))
        if d<=NR: t=d/NR; wn[k_]=float(1-np.clip((c[2]-rco[1]-0.02)/0.06,0,1))*(1-t*t*(3-2*t) if d>0.02 else 1.0)*(lambda u:u*u*(3-2*u))(float(np.clip((2.36-c[2])/0.16,0,1)))   # di atas bibir cangkang (z>2.36) tidak diubah: garis jahitan tepi harus tetap tampak
    cnt=np.bincount(ed.ravel(),minlength=len(co)).astype(float); cnt[cnt==0]=1
    for _ in range(NIT):
        ns=np.zeros_like(nm); np.add.at(ns,ed[:,0],nm[ed[:,1]]); np.add.at(ns,ed[:,1],nm[ed[:,0]])
        nm=nm+(wn*0.6)[:,None]*(ns/cnt[:,None]-nm); nm/=np.maximum(np.linalg.norm(nm,axis=1,keepdims=True),1e-9)
    me.normals_split_custom_set_from_vertices([tuple(v) for v in nm]); log('rimfill normal dihaluskan',kname,int((wn>0).sum()))
if (not RAW): _rimfill('Kursi_Kiri','Sandaran_Belakang_Kiri_02',-1.40,0.02,0.60,2.80)
elif RIM: _rimfill('Kursi_Kiri','Sandaran_Belakang_Kiri_02',-1.40,0.02,0.60,2.80,R=0,MAXPULL=0,SMR=1e-6,SMIT=0,NR=1e-6,NIT=0)   # hanya tekan serpihan kulit yang menembus cangkang; tanpa penghalusan (jahitan aman)
if (not RAW): _rimfill('Kursi_Kanan','Sandaran_Belakang_Kanan_02',0.02,1.45,0.60,2.80)
elif RIM: _rimfill('Kursi_Kanan','Sandaran_Belakang_Kanan_02',0.02,1.45,0.60,2.80,R=0,MAXPULL=0,SMR=1e-6,SMIT=0,NR=1e-6,NIT=0)

# ---- gelombang kulit di dinding samping sepanjang tepi cangkang: pita frekuensi menengah dihaluskan, detail halus (alur jahitan) dikembalikan utuh
WAVE=os.environ.get('WAVE','1')=='1'
def _wave(kname,sname,x0,x1,z0,z1,ST=0.005,SMR=0.14,BIG=int(os.environ.get('WBIG','80')),SMALL=int(os.environ.get('WSMALL','14')),ZTOP=2.36):
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector, kdtree
    dg=bpy.context.evaluated_depsgraph_get()
    sh=BVHTree.FromObject(bpy.data.objects[sname].evaluated_get(dg),dg)
    xs=np.arange(x0,x1,ST); zs=np.arange(z0,z1,ST); Y=np.full((len(zs),len(xs)),np.nan)
    for i,z in enumerate(zs):
        for j,x in enumerate(xs):
            r=sh.ray_cast(Vector((x,2.0,z)),Vector((0,-1,0)))
            if r[0] is not None: Y[i,j]=r[0].y
    M=~np.isnan(Y); Pm=np.pad(M,1,constant_values=False)
    B=M&~(Pm[:-2,1:-1]&Pm[2:,1:-1]&Pm[1:-1,:-2]&Pm[1:-1,2:])
    bi,bj=np.nonzero(B)
    kd=kdtree.KDTree(len(bi))
    for n,(i,j) in enumerate(zip(bi,bj)): kd.insert((xs[j],zs[i],0),n)
    kd.balance()
    me=bpy.data.objects[kname].data; NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    wv=np.zeros(NV)
    for k_ in np.nonzero((co[:,0]>=x0)&(co[:,0]<x1)&(co[:,2]>=z0)&(co[:,2]<z1))[0]:
        c=co[k_]; i=int(round((c[2]-z0)/ST)); j=int(round((c[0]-x0)/ST))
        if i<0 or j<0 or i>=len(zs) or j>=len(xs) or M[i,j]: continue
        d=kd.find((c[0],c[2],0))[2]
        if d<=SMR: t=d/SMR; wv[k_]=1-t*t*(3-2*t) if d>0.02 else 1.0
    zf=np.clip((ZTOP-co[:,2])/0.16,0,1); wv=wv*zf*zf*(3-2*zf)   # di atas bibir cangkang (garis jahitan tepi) tidak diubah
    yf=np.clip((co[:,1]+0.74)/0.08,0,1); wv=wv*yf*yf*(3-2*yf)   # hanya dinding sandaran (y>-0.66); bolster dudukan di depannya tidak disentuh
    cnt=np.bincount(ed.ravel(),minlength=NV).astype(float); cnt[cnt==0]=1
    def lap(c0,it):
        c=c0.copy()
        for _ in range(it):
            ns=np.zeros_like(c); np.add.at(ns,ed[:,0],c[ed[:,1]]); np.add.at(ns,ed[:,1],c[ed[:,0]])
            c=c+(wv*0.5)[:,None]*(ns/cnt[:,None]-c)
        return c
    Lg=lap(co,BIG); Sm=lap(co,SMALL)
    new=Lg+(co-Sm)
    me.vertices.foreach_set('co',new.ravel()); me.update(); log('wave',kname,int((wv>0).sum()),float(np.abs(new-co).max()))
if WAVE:
    _wave('Kursi_Kiri','Sandaran_Belakang_Kiri_02',-1.40,0.02,0.60,2.80)
    _wave('Kursi_Kanan','Sandaran_Belakang_Kanan_02',0.02,1.45,0.60,2.80)

# ---- sudut bawah dinding samping sandaran (sisi luar & dalam, tiap kursi): penyok/kerutan kecil dihaluskan.
# Hanya perpindahan searah normal (maks 10 mm) pada pita frekuensi menengah -> tidak ada duri, alur jahitan sempit tetap
def _smooth_corner(kname,mirror,IT=int(os.environ.get('CIT','80')),DET=int(os.environ.get('CDET','20')),CAP=float(os.environ.get('CCAP','0.010'))):
    me=bpy.data.objects[kname].data; NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    nm=np.zeros(NV*3); me.vertices.foreach_get('normal',nm); nm=nm.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    sm=lambda u:u*u*(3-2*u)
    xs=(0.049-co[:,0]) if mirror else co[:,0]
    wx=np.maximum(sm(np.clip((xs-1.10)/0.04,0,1))*sm(np.clip((1.40-xs)/0.04,0,1)),sm(np.clip((xs-0.00)/0.04,0,1))*sm(np.clip((0.32-xs)/0.04,0,1)))
    w=wx*sm(np.clip((co[:,1]+0.80)/0.04,0,1))*sm(np.clip((-0.45-co[:,1])/0.04,0,1))*sm(np.clip((co[:,2]-0.97)/0.04,0,1))*sm(np.clip((1.40-co[:,2])/0.08,0,1))
    cnt=np.bincount(ed.ravel(),minlength=NV).astype(float); cnt[cnt==0]=1
    def lap(c0,it):
        c=c0.copy()
        for _ in range(it):
            ns=np.zeros_like(c); np.add.at(ns,ed[:,0],c[ed[:,1]]); np.add.at(ns,ed[:,1],c[ed[:,0]])
            c=c+(w*0.5)[:,None]*(ns/cnt[:,None]-c)
        return c
    d=np.einsum('ij,ij->i',lap(co,IT)-lap(co,DET),nm)
    new=co+nm*np.clip(d,-CAP,CAP)[:,None]
    me.vertices.foreach_set('co',new.ravel()); me.update(); log('smooth_corner',kname,int((w>0).sum()),float(np.abs(new-co).max()))
if os.environ.get('CORNER','0')=='1': _smooth_corner('Kursi_Kiri',True); _smooth_corner('Kursi_Kanan',False)
# ---- dinding samping sandaran (seluruh sisi luar/dalam tiap kursi): gelombang lebar (3-15 cm) dihaluskan. Perpindahan hanya searah normal, maks 8 mm,
#      pita frekuensi menengah saja -> alur jahitan sempit & bentuk kontur tetap; tepi atas (garis jahitan bahu) tidak disentuh
def _wall_geo(kname,mirror):
    me=bpy.data.objects[kname].data; NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    nm=np.zeros(NV*3); me.vertices.foreach_get('normal',nm); nm=nm.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    sm=lambda u:u*u*(3-2*u)
    xs=(0.049-co[:,0]) if mirror else co[:,0]
    wx=np.maximum(sm(np.clip((xs-1.10)/0.04,0,1))*sm(np.clip((1.40-xs)/0.04,0,1)),sm(np.clip((xs-0.00)/0.04,0,1))*sm(np.clip((0.32-xs)/0.04,0,1)))
    return me,co,nm,ed,sm,wx
def _lapf(co,ed,w,it):
    NV=len(co); cnt=np.bincount(ed.ravel(),minlength=NV).astype(float); cnt[cnt==0]=1; c=co.copy()
    for _ in range(it):
        ns=np.zeros_like(c); np.add.at(ns,ed[:,0],c[ed[:,1]]); np.add.at(ns,ed[:,1],c[ed[:,0]])
        c=c+(w*0.5)[:,None]*(ns/cnt[:,None]-c)
    return c
def _smooth_wall(kname,mirror,IT=300,DET=14,CAP=0.008):
    me,co,nm,ed,sm,wx=_wall_geo(kname,mirror)
    w=wx*sm(np.clip((co[:,1]+0.80)/0.04,0,1))*sm(np.clip((-0.10-co[:,1])/0.04,0,1))*sm(np.clip((co[:,2]-1.00)/0.06,0,1))*sm(np.clip((2.50-co[:,2])/0.15,0,1))
    d=np.einsum('ij,ij->i',_lapf(co,ed,w,IT)-_lapf(co,ed,w,DET),nm)
    new=co+nm*np.clip(d,-CAP,CAP)[:,None]
    me.vertices.foreach_set('co',new.ravel()); me.update(); log('smooth_wall',kname,int((w>0).sum()),float(np.abs(new-co).max()))
# penyok/kerutan kecil yang tajam di dinding bawah: titik yang menyimpang >2,5 mm dari permukaan halus dideteksi, diperluas, lalu dihaluskan penuh (normal saja, maks 8 mm)
def _fix_dimples(kname,mirror,TH=0.0025,CAP=0.008):
    me,co,nm,ed,sm,wx=_wall_geo(kname,mirror)
    w=wx*sm(np.clip((co[:,1]+0.80)/0.04,0,1))*sm(np.clip((-0.45-co[:,1])/0.04,0,1))*sm(np.clip((co[:,2]-0.97)/0.04,0,1))*sm(np.clip((1.40-co[:,2])/0.08,0,1))
    r=np.abs(np.einsum('ij,ij->i',co-_lapf(co,ed,w,4),nm))*(w>0.5)
    m=(r>TH).astype(float); NV=len(co)
    for _ in range(4):   # perluas 4 cincin
        t=m.copy(); np.maximum.at(t,ed[:,0],m[ed[:,1]]); np.maximum.at(t,ed[:,1],m[ed[:,0]]); m=t
    wm=_lapf(m[:,None].repeat(3,1),ed,np.ones(NV),3)[:,0]*w   # tepi masker memudar
    d=np.einsum('ij,ij->i',_lapf(co,ed,wm,40)-co,nm)
    new=co+nm*np.clip(d,-CAP,CAP)[:,None]
    me.vertices.foreach_set('co',new.ravel()); me.update(); log('fix_dimples',kname,int((r>TH).sum()),int((wm>0.05).sum()),float(np.abs(new-co).max()))
if os.environ.get('WALL','0')=='1':
    for _k,_m in (('Kursi_Kiri',True),('Kursi_Kanan',False)): _smooth_wall(_k,_m); _fix_dimples(_k,_m)
# ---- dinding samping LUAR tiap kursi: gelombang landai (amplitudo kecil, skala 3-15 cm) dihaluskan.
#      Koreksi = pita frekuensi menengah searah normal, DIREDAM bila besar (tepi/lipatan/jahitan tebal punya selisih besar -> tidak berubah),
#      alur jahitan sempit tidak ada di pita ini -> tetap
def _wall_soft(kname,mirror,IT=300,DET=14,SIG=0.006):
    me,co,nm,ed,sm,wx=_wall_geo(kname,mirror)
    xs=(0.049-co[:,0]) if mirror else co[:,0]
    w=sm(np.clip((xs-1.08)/0.04,0,1))*sm(np.clip((1.40-xs)/0.04,0,1))*sm(np.clip((co[:,1]+0.92)/0.05,0,1))*sm(np.clip((-0.10-co[:,1])/0.05,0,1))*sm(np.clip((co[:,2]-0.97)/0.05,0,1))*sm(np.clip((2.30-co[:,2])/0.15,0,1))
    d=np.einsum('ij,ij->i',_lapf(co,ed,w,IT)-_lapf(co,ed,w,DET),nm)
    d=d*np.exp(-(d/SIG)**2)
    new=co+nm*d[:,None]
    me.vertices.foreach_set('co',new.ravel()); me.update(); log('wall_soft',kname,int((w>0).sum()),float(np.abs(new-co).max()))
if os.environ.get('WALL2','0')=='1':
    _wall_soft('Kursi_Kiri',True); _wall_soft('Kursi_Kanan',False)
# ---- sudut bawah belakang dinding samping (tepat di atas bibir cangkang, di dekat rusuk tepi belakang): kerutan kecil dihaluskan.
#      Hanya searah normal (maks CAP2), area kecil (y -0.76..-0.55, z 0.935..1.12) -> jahitan bibir (z<0.935) & bentuk lain tidak berubah
def _fix_corner2(kname,mirror,IT=int(os.environ.get('C2IT','30')),CAP=float(os.environ.get('C2CAP','0.008'))):
    me,co,nm,ed,sm,wx=_wall_geo(kname,mirror)
    xs=(0.049-co[:,0]) if mirror else co[:,0]
    w=sm(np.clip((xs-1.12)/0.04,0,1))*sm(np.clip((1.45-xs)/0.04,0,1))*sm(np.clip((co[:,1]+0.80)/0.04,0,1))*sm(np.clip((-0.53-co[:,1])/0.03,0,1))*sm(np.clip((co[:,2]-0.935)/0.02,0,1))*sm(np.clip((1.14-co[:,2])/0.06,0,1))
    d=np.einsum('ij,ij->i',_lapf(co,ed,w,IT)-co,nm)
    new=co+nm*np.clip(d,-CAP,CAP)[:,None]
    me.vertices.foreach_set('co',new.ravel()); me.update(); log('fix_corner2',kname,int((w>0).sum()),float(np.abs(new-co).max()))
# ---- pinggang belakang dudukan (pita kulit di bawah panel belakang sandaran): kerutan/bintik kecil dihaluskan (normal saja, maks CAP3) -> jahitan panel (z>0.93) tidak disentuh
def _fix_skirt(kname,mirror,IT=int(os.environ.get('SKIT','40')),CAP=float(os.environ.get('SKCAP','0.006'))):
    me,co,nm,ed,sm,wx=_wall_geo(kname,mirror)
    xs=(0.049-co[:,0]) if mirror else co[:,0]
    w=sm(np.clip((xs-0.04)/0.04,0,1))*sm(np.clip((1.34-xs)/0.04,0,1))*sm(np.clip((co[:,1]+0.66)/0.04,0,1))*sm(np.clip((co[:,2]-0.70)/0.04,0,1))*sm(np.clip((0.955-co[:,2])/0.015,0,1))
    d=np.einsum('ij,ij->i',_lapf(co,ed,w,IT)-co,nm)
    new=co+nm*np.clip(d,-CAP,CAP)[:,None]
    # sisi atas pita (menyentuh bibir panel): segitiga panjang/tipis hasil tambal scan -> Laplace berbasis RADIUS 3D (bukan edge) pada pita sempit, perpindahan maks SPK
    from mathutils import kdtree
    wt=w*sm(np.clip((co[:,2]-0.79)/0.02,0,1))*sm(np.clip((0.89-co[:,2])/0.03,0,1)); R=float(os.environ.get('SRAD','0.03')); cur=new.copy()
    reg=np.nonzero(w>0)[0]; act=np.nonzero(wt>0)[0]
    for _it in range(int(os.environ.get('SRIT','6'))):
        kd=kdtree.KDTree(len(reg))
        for n_,v in enumerate(reg): kd.insert(cur[v],n_)
        kd.balance(); nxt=cur.copy()
        for v in act:
            nb=[reg[k_] for _,k_,_d in kd.find_range(cur[v],R)]
            nxt[v]=cur[v]+wt[v]*(cur[nb].mean(0)-cur[v])
        cur=nxt
    dv=cur-new; L=np.linalg.norm(dv,axis=1,keepdims=True); dv=dv*np.minimum(1,float(os.environ.get('SPK','0.03'))/np.maximum(L,1e-9)); new=new+dv
    me.vertices.foreach_set('co',new.ravel()); me.update(); log('fix_skirt',kname,int((w>0).sum()),float(np.abs(new-co).max()))
# ---- pojok bawah belakang sisi dalam (dekat tengah, di samping sudut panel belakang) kursi kiri: serpihan/kerutan kecil dihaluskan; area kecil, sudut panel (objek terpisah) tidak disentuh
def _fix_inner_corner(kname,mirror,IT=int(os.environ.get('ICIT','40')),CAP=float(os.environ.get('ICCAP','0.010'))):
    me,co,nm,ed,sm,wx=_wall_geo(kname,mirror)
    xs=(0.049-co[:,0]) if mirror else co[:,0]
    w=sm(np.clip((xs+0.03)/0.03,0,1))*sm(np.clip((0.16-xs)/0.04,0,1))*sm(np.clip((co[:,1]+0.80)/0.04,0,1))*sm(np.clip((-0.46-co[:,1])/0.03,0,1))*sm(np.clip((co[:,2]-0.84)/0.03,0,1))*sm(np.clip((1.25-co[:,2])/0.07,0,1))
    d=np.einsum('ij,ij->i',_lapf(co,ed,w,IT)-co,nm)
    new=co+nm*np.clip(d,-CAP,CAP)[:,None]
    me.vertices.foreach_set('co',new.ravel()); me.update(); log('fix_inner_corner',kname,int((w>0).sum()),float(np.abs(new-co).max()))
if os.environ.get('ICORNER','1')=='1': _fix_inner_corner('Kursi_Kiri',True)
# ---- lidah kulit di pojok kiri-bawah panel belakang kursi kiri (sisi dalam): gigi/serpihan tepi hasil tambal scan -> Laplace berbasis RADIUS 3D pada area kecil (elipsoid), perpindahan maks 14 mm
def _fix_tongue(kname,C=(-0.07,-0.595,0.855),RD=(0.05,0.05,0.05),R=0.02,IT=14,CAP=0.014):
    from mathutils import kdtree
    me=bpy.data.objects[kname].data; NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    sm=lambda u:u*u*(3-2*u)
    w=sm(np.clip(1-np.sqrt((((co-np.array(C))/np.array(RD))**2).sum(1)),0,1))
    reg=np.nonzero(w>0)[0]; cur=co.copy()
    for _ in range(IT):
        kd=kdtree.KDTree(len(reg))
        for n_,v in enumerate(reg): kd.insert(cur[v],n_)
        kd.balance(); nxt=cur.copy()
        for v in reg:
            nb=[reg[k_] for _,k_,_d in kd.find_range(cur[v],R)]
            nxt[v]=cur[v]+w[v]*0.8*(cur[nb].mean(0)-cur[v])
        cur=nxt
    dv=cur-co; L=np.linalg.norm(dv,axis=1,keepdims=True); dv*=np.minimum(1,CAP/np.maximum(L,1e-9))
    me.vertices.foreach_set('co',(co+dv).ravel()); me.update(); log('fix_tongue',kname,len(reg),float(np.linalg.norm(dv,axis=1).max()))
if os.environ.get('TONGUE','1')=='1': _fix_tongue('Kursi_Kiri')
# ---- ujung lidah kulit menempel ke tepi panel: titik kulit yang <12 mm dari permukaan panel ditarik ke permukaan panel (tenggelam 2 mm) -> batas kulit/panel mengikuti kontur panel, tanpa gigi
def _snap_to_panel(kname,pname,C=(-0.085,-0.59,0.855),RD=(0.06,0.06,0.06),D=0.012,SINK=0.002):
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    me=bpy.data.objects[kname].data; NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    sm=lambda u:u*u*(3-2*u)
    w=sm(np.clip((1-np.sqrt((((co-np.array(C))/np.array(RD))**2).sum(1)))*2,0,1))
    dg=bpy.context.evaluated_depsgraph_get(); bv=BVHTree.FromObject(bpy.data.objects[pname].evaluated_get(dg),dg)
    new=co.copy(); n=0
    for i in np.nonzero(w>0)[0]:
        loc,nor,idx,dist=bv.find_nearest(Vector(co[i]))
        if loc is not None and dist<D:
            tgt=np.array(loc)-np.array(nor)*SINK; new[i]=co[i]+w[i]*sm(np.clip((D-dist)/(D*0.5),0,1))*(tgt-co[i]); n+=1
    me.vertices.foreach_set('co',new.ravel()); me.update(); log('snap_panel',kname,n,float(np.abs(new-co).max()))
if os.environ.get('SNAP','1')=='1': _snap_to_panel('Kursi_Kiri','Sandaran_Belakang_Kiri_02')
# ---- pita kulit di bawah cangkang belakang (kedua kursi): cekungan/lubang kecil bersudut yang tampak sebagai bercak hitam dihaluskan.
#      Hanya koordinat Y (arah menonjol pita) yang dihaluskan dengan Laplace edge berulang pada subset vertex; X/Z tetap -> tidak "kusut". Jahitan bibir panel (z>0.805) tidak disentuh.
def _fix_band(kname,mirror,X0=0.24,X1=1.10,Z0=0.66,Z1=0.86,IT=int(os.environ.get('BNDIT','1500')),NEG=0.03,CAP=0.03):
    me=bpy.data.objects[kname].data; NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    sm=lambda u:u*u*(3-2*u)
    xs=(0.049-co[:,0]) if mirror else co[:,0]
    w=sm(np.clip((xs-X0)/0.05,0,1))*sm(np.clip((X1-xs)/0.05,0,1))*sm(np.clip((co[:,2]-Z0)/0.02,0,1))*sm(np.clip((Z1-co[:,2])/0.02,0,1))*sm(np.clip((co[:,1]+0.62)/0.04,0,1))
    inreg=w>0; em=inreg[ed[:,0]]|inreg[ed[:,1]]; es=ed[em]; ids=np.unique(es.ravel()); mp=-np.ones(NV,dtype=np.int64); mp[ids]=np.arange(len(ids))
    e0=mp[es[:,0]]; e1=mp[es[:,1]]; cc=co[ids].copy(); ws=w[ids]; cnt=np.bincount(np.concatenate([e0,e1]),minlength=len(ids)).astype(float); cnt[cnt==0]=1
    for _ in range(IT):
        ns=np.zeros_like(cc); np.add.at(ns,e0,cc[e1]); np.add.at(ns,e1,cc[e0]); cc=cc+(ws*0.5)[:,None]*(ns/cnt[:,None]-cc)
    new=co.copy(); new[ids,1]+=np.clip(cc[:,1]-co[ids,1],-NEG,CAP)
    me.vertices.foreach_set('co',new.ravel()); me.update(); log('fix_band',kname,int(inreg.sum()),float(np.abs(new-co).max()))
if os.environ.get('BAND','1')=='1': _fix_band('Kursi_Kiri',True); _fix_band('Kursi_Kanan',False)
if os.environ.get('SKIRT','0')=='1': _fix_skirt('Kursi_Kiri',True); _fix_skirt('Kursi_Kanan',False)
if os.environ.get('CORNER2','1')=='1': _fix_corner2('Kursi_Kiri',True); _fix_corner2('Kursi_Kanan',False)
def _deepen(kname,x0,x1,z0,z1,IT=4,A=1.3,CAP=0.0035):
    # perdalam alur jahitan di sandaran (cekungan halus ditonjolkan seperti unsharp-mask); hanya bagian menghadap belakang
    o=bpy.data.objects[kname]; me=o.data
    co=np.zeros(len(me.vertices)*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    nm=np.zeros(len(me.vertices)*3); me.vertices.foreach_get('normal',nm); nm=nm.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    sel=(co[:,0]>=x0)&(co[:,0]<x1)&(co[:,2]>=z0)&(co[:,2]<z1)
    wy=np.clip((np.abs(nm[:,1])-0.72)/0.15,0,1); wy=wy*wy*(3-2*wy); sel=sel&(wy>0)
    wz=np.clip((co[:,2]-z0)/0.08,0,1)*np.clip((z1-co[:,2])/0.08,0,1); wz=wz*wz*(3-2*wz)
    cnt=np.bincount(ed.ravel(),minlength=len(co)).astype(float); cnt[cnt==0]=1
    b=co.copy()
    for _ in range(IT):
        ns=np.zeros_like(b); np.add.at(ns,ed[:,0],b[ed[:,1]]); np.add.at(ns,ed[:,1],b[ed[:,0]])
        b=np.where(sel[:,None],ns/cnt[:,None],b)
    d=np.einsum('ij,ij->i',b-co,nm)
    dep=np.clip(d,0,CAP)*A*sel*wz*wy
    new=co-nm*dep[:,None]
    me.vertices.foreach_set('co',new.ravel()); me.update()
    log('deepen',kname,int((dep>1e-5).sum()),float(dep.max()))
if not RAW: _deepen('Kursi_Kiri',-1.40,0.02,2.10,3.2)
if not RAW: _deepen('Kursi_Kanan',0.02,1.45,2.10,3.2)
def _groove_back(kname,x0,x1,z0,IT=2,A=2.0,CAP=0.005):
    # alur jahitan di kulit belakang sandaran dipertegas. Titik belakang = sinar ke +y tidak mengenai kulit lain (tak bergantung arah normal/winding); bagian depan tidak disentuh
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    o=bpy.data.objects[kname]; me=o.data; NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    nv=np.zeros(NV*3); me.vertices.foreach_get('normal',nv); nv=nv.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    nv=nv*np.where(nv[:,1:2]<0,-1.0,1.0)   # arah luar belakang (+y)
    u=np.clip((nv[:,1]-0.65)/0.15,0,1); w=u*u*(3-2*u)
    w=w*np.clip((co[:,2]-z0)/0.25,0,1)*((co[:,0]>=x0)&(co[:,0]<x1))
    _dg=bpy.context.evaluated_depsgraph_get(); _bv=BVHTree.FromObject(o.evaluated_get(_dg),_dg)
    for k_ in np.nonzero(w>0)[0]:
        if _bv.ray_cast(Vector(co[k_]+Vector((0,0.004,0))),Vector((0,1,0)))[0] is not None: w[k_]=0
    cnt=np.bincount(ed.ravel(),minlength=NV).astype(float); cnt[cnt==0]=1
    b=co.copy()
    for _ in range(IT):
        ns=np.zeros_like(b); np.add.at(ns,ed[:,0],b[ed[:,1]]); np.add.at(ns,ed[:,1],b[ed[:,0]])
        b=np.where((w>0)[:,None],ns/cnt[:,None],b)
    d=np.einsum('ij,ij->i',b-co,nv); gr=np.clip(d,0,CAP)*A*w
    # cekungan/gelombang lebar di kulit belakang atas dihaluskan (Laplacian skala besar), alur jahitan sempit dipasang lagi sesudahnya
    for _ in range(3):   # kedalaman alur dirata-ratakan sepanjang garis supaya tidak bergerigi
        ns=np.zeros_like(gr); np.add.at(ns,ed[:,0],gr[ed[:,1]]); np.add.at(ns,ed[:,1],gr[ed[:,0]])
        gr=0.5*gr+0.5*ns/cnt
    co2=co.copy(); ws=np.clip(w*1.0,0,1)
    for _ in range(70):
        ns=np.zeros_like(co2); np.add.at(ns,ed[:,0],co2[ed[:,1]]); np.add.at(ns,ed[:,1],co2[ed[:,0]])
        co2=co2+(ws*0.5)[:,None]*(ns/cnt[:,None]-co2)
    me.vertices.foreach_set('co',(co2-nv*gr[:,None]).ravel()); me.update()
    # normal per-loop di area ini diganti normal geometri yang dihaluskan (loop lain tak diubah, tepi tajam tetap)
    gv=np.zeros(NV*3); me.vertices.foreach_get('normal',gv); gv=gv.reshape(-1,3)
    gm=np.clip(d/0.0008,0,1); wn=ws*(1-gm)
    for _ in range(60):
        ns=np.zeros_like(gv); np.add.at(ns,ed[:,0],gv[ed[:,1]]); np.add.at(ns,ed[:,1],gv[ed[:,0]])
        gv=gv+(wn*0.6)[:,None]*(ns/cnt[:,None]-gv); gv/=np.maximum(np.linalg.norm(gv,axis=1,keepdims=True),1e-9)
    lv=np.zeros(len(me.loops),dtype=np.int64); me.loops.foreach_get('vertex_index',lv)
    cn=np.zeros(len(me.loops)*3); me.corner_normals.foreach_get('vector',cn); cn=cn.reshape(-1,3)
    wl=wn[lv][:,None]; nn=cn*(1-wl)+gv[lv]*wl; nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-9)
    me.normals_split_custom_set([tuple(v) for v in nn])
    log('groove_back',kname,int((w>0).sum()),int((gr>1e-5).sum()))
if not RAW: _groove_back('Kursi_Kiri',-1.40,0.02,2.0)
if not RAW: _groove_back('Kursi_Kanan',0.02,1.45,2.0)
# ---- panel tengah sandaran bagian atas (sisi depan): tonjolan lembut diratakan (Laplacian berbobot, tepi panel/jahitan samping tidak disentuh), normal ikut dihaluskan
def _flat_front(kname,xc,x0,x1,z0,z1,FX=0.06,FZ=0.06,IT=250):
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    o=bpy.data.objects[kname]; me=o.data; NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    sm=lambda u:u*u*(3-2*u)
    w=sm(np.clip((co[:,0]-x0)/FX,0,1))*sm(np.clip((x1-co[:,0])/FX,0,1))*sm(np.clip((co[:,2]-z0)/FZ,0,1))*sm(np.clip((z1-co[:,2])/FZ,0,1))
    dg=bpy.context.evaluated_depsgraph_get(); bv=BVHTree.FromObject(o.evaluated_get(dg),dg)
    for k_ in np.nonzero(w>0)[0]:   # hanya muka depan (-y): sinar ke depan tidak mengenai kulit lain
        if bv.ray_cast(Vector(co[k_])+Vector((0,-0.004,0)),Vector((0,-1,0)))[0] is not None: w[k_]=0
    cnt=np.bincount(ed.ravel(),minlength=NV).astype(float); cnt[cnt==0]=1
    c2=co.copy()
    for _ in range(IT):
        ns=np.zeros_like(c2); np.add.at(ns,ed[:,0],c2[ed[:,1]]); np.add.at(ns,ed[:,1],c2[ed[:,0]])
        c2=c2+(w*0.5)[:,None]*(ns/cnt[:,None]-c2)
    me.vertices.foreach_set('co',c2.ravel()); me.update()
    gv=np.zeros(NV*3); me.vertices.foreach_get('normal',gv); gv=gv.reshape(-1,3)
    for _ in range(80):
        ns=np.zeros_like(gv); np.add.at(ns,ed[:,0],gv[ed[:,1]]); np.add.at(ns,ed[:,1],gv[ed[:,0]])
        gv=gv+(w*0.6)[:,None]*(ns/cnt[:,None]-gv); gv/=np.maximum(np.linalg.norm(gv,axis=1,keepdims=True),1e-9)
    lv=np.zeros(len(me.loops),dtype=np.int64); me.loops.foreach_get('vertex_index',lv)
    cn=np.zeros(len(me.loops)*3); me.corner_normals.foreach_get('vector',cn); cn=cn.reshape(-1,3)
    wl=w[lv][:,None]; nn=cn*(1-wl)+gv[lv]*wl; nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-9)
    me.normals_split_custom_set([tuple(v) for v in nn])
    log('flat_front',kname,int((w>0).sum()),float(np.abs(c2-co).max()))
_xl=W(bpy.data.objects['Kursi_Kiri'])[:,0]; _xr=W(bpy.data.objects['Kursi_Kanan'])[:,0]; _off=float(_xr.min()-_xl.min())
_FF=dict(z0=2.30,z1=2.72,FZ=0.05)
_flat_front('Kursi_Kiri',-0.645,-0.88,-0.41,**_FF)
_flat_front('Kursi_Kanan',-0.645+_off,-0.88+_off,-0.41+_off,**_FF)
# ---- kulit belakang sandaran: tanpa peta normal (butir kulit di UV scan bagian belakang tampak bergelombang di web; di Blender halus)
def _backmats():
    out=[]
    for nm in ('leather_main','leather_pattern','leather_accent'):
        m=LM[nm].copy(); m.name=nm+'__back'
        nt=m.node_tree
        for _b in [x for x in nt.nodes if x.type=='BSDF_PRINCIPLED']: _b.inputs['Roughness'].default_value=float(os.environ.get('WROUGH','0.85'))   # dinding samping lebih doff: pantulan cahaya menyebar, gelombang tidak tampak
        for n in [n for n in nt.nodes if n.type in ('NORMAL_MAP',)]: nt.nodes.remove(n)
        for n in [n for n in nt.nodes if n.type=='TEX_IMAGE' and n.image is nrm]: nt.nodes.remove(n)
        out.append(m)
    return out
BM=_backmats()
def _smooth_rear(kname,z0=1.3):
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    o=bpy.data.objects[kname]; me=o.data; n=len(me.polygons)
    for m in BM: me.materials.append(m)
    c=np.zeros(n*3); me.polygons.foreach_get('center',c); c=c.reshape(-1,3)
    nz=np.zeros(n*3); me.polygons.foreach_get('normal',nz); nz=nz.reshape(-1,3)
    mi=np.zeros(n,dtype=np.int32); me.polygons.foreach_get('material_index',mi)
    dg=bpy.context.evaluated_depsgraph_get(); bv=BVHTree.FromObject(o.evaluated_get(dg),dg)
    cand=np.nonzero((np.abs(nz[:,1])>0.35)&(c[:,2]>z0))[0]; k=0
    for i in cand:
        if bv.ray_cast(Vector(c[i])+Vector((0,0.004,0)),Vector((0,1,0)))[0] is None: mi[i]+=3; k+=1
    me.polygons.foreach_set('material_index',mi); me.update(); log('belakang tanpa normal map',kname,k)
if not RAW: _smooth_rear('Kursi_Kiri'); _smooth_rear('Kursi_Kanan')
# ---- dinding samping luar sandaran: peta normal tekstur kulit (butir) di UV scan tampak bergelombang di web -> muka dinding luar memakai bahan tanpa peta normal
#      (seperti kulit belakang). Geometri & jahitan tidak diubah sama sekali.
def _side_nonormal(kname,mirror,z0=0.95,z1=float(os.environ.get('SZ1','3.3'))):
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    o=bpy.data.objects[kname]; me=o.data; n=len(me.polygons)
    if len(me.materials)==3:
        for m in BM: me.materials.append(m)
    c=np.zeros(n*3); me.polygons.foreach_get('center',c); c=c.reshape(-1,3)
    nz=np.zeros(n*3); me.polygons.foreach_get('normal',nz); nz=nz.reshape(-1,3)
    mi=np.zeros(n,dtype=np.int32); me.polygons.foreach_get('material_index',mi)
    sg=-1.0 if mirror else 1.0; xs=(0.049-c[:,0]) if mirror else c[:,0]
    dg=bpy.context.evaluated_depsgraph_get(); bv=BVHTree.FromObject(o.evaluated_get(dg),dg)
    cand=np.nonzero((xs>1.10)&(np.abs(nz[:,0])>float(os.environ.get('SNX','0.3')))&(c[:,2]>z0)&(c[:,2]<z1)&(c[:,1]>-0.95)&(c[:,1]<-0.05)&(mi<3))[0]; k=0
    for i in cand:
        if bv.ray_cast(Vector(c[i])+Vector((sg*0.004,0,0)),Vector((sg,0,0)))[0] is None: mi[i]+=3; k+=1
    me.polygons.foreach_set('material_index',mi); me.update(); log('sisi luar tanpa normal map',kname,k)
if os.environ.get('SIDEMAP','1')=='1' and RAW: _side_nonormal('Kursi_Kiri',True); _side_nonormal('Kursi_Kanan',False)
# ---- dinding samping luar: bercak bergelombang pada warna gelap berasal dari normal vertex yang bergoyang (pantulan specular), bukan dari bentuk.
#      Hanya NORMAL (bukan posisi) yang dihaluskan dengan pita frekuensi menengah: n + (Laplace besar - Laplace kecil). Geometri & alur jahitan (detail halus) tidak berubah.
def _side_nsmooth(kname,mirror,IT=int(os.environ.get('NBIG','300')),DET=int(os.environ.get('NSMALL','14'))):
    me,co,nm,ed,sm,wx=_wall_geo(kname,mirror)
    xs=(0.049-co[:,0]) if mirror else co[:,0]
    w=sm(np.clip((xs-1.08)/0.04,0,1))*sm(np.clip((1.40-xs)/0.04,0,1))*sm(np.clip((co[:,1]+0.92)/0.05,0,1))*sm(np.clip((-0.10-co[:,1])/0.05,0,1))*sm(np.clip((co[:,2]-0.97)/0.05,0,1))*sm(np.clip((2.30-co[:,2])/0.15,0,1))
    dn=(_lapf(nm,ed,w,IT)-_lapf(nm,ed,w,DET))
    mg=np.linalg.norm(dn,axis=1); dn=dn*np.exp(-(mg/float(os.environ.get('NSIG','0.08')))**2)[:,None]
    lv=np.zeros(len(me.loops),dtype=np.int64); me.loops.foreach_get('vertex_index',lv)
    cn=np.array([tuple(n.vector) for n in me.corner_normals])
    nn=cn+dn[lv]*w[lv][:,None]
    nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-9)
    me.normals_split_custom_set([tuple(v) for v in nn]); me.update()
    log('side_nsmooth',kname,int((w>0).sum()),float(np.abs(dn).max()))
if os.environ.get('NNORM','0')=='1' and RAW: _side_nsmooth('Kursi_Kiri',True); _side_nsmooth('Kursi_Kanan',False)

# ---- normal halus pada pita bawah cangkang (kedua kursi): bintik bayangan dari normal vertex yang kasar dihilangkan; hanya normal, geometri tetap
def _band_normals(kname,mirror,X0=0.24,X1=1.10,NI=60):
    me=bpy.data.objects[kname].data; NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    sm=lambda u:u*u*(3-2*u); xs=(0.049-co[:,0]) if mirror else co[:,0]
    wn=sm(np.clip((xs-X0+0.05)/0.05,0,1))*sm(np.clip((X1+0.05-xs)/0.05,0,1))*sm(np.clip((co[:,2]-0.64)/0.02,0,1))*sm(np.clip((0.92-co[:,2])/0.02,0,1))*sm(np.clip((co[:,1]+0.62)/0.04,0,1))
    act=np.nonzero(wn>0)[0]; inreg=wn>0; em=inreg[ed[:,0]]|inreg[ed[:,1]]; es=ed[em]; ids=np.unique(es.ravel()); mp=-np.ones(NV,dtype=np.int64); mp[ids]=np.arange(len(ids))
    e0=mp[es[:,0]]; e1=mp[es[:,1]]
    vn=np.array([tuple(v.normal) for v in me.vertices]); c2=vn[ids].copy(); ws=wn[ids]; cnt=np.bincount(np.concatenate([e0,e1]),minlength=len(ids)).astype(float); cnt[cnt==0]=1
    for _ in range(NI):
        ns=np.zeros_like(c2); np.add.at(ns,e0,c2[e1]); np.add.at(ns,e1,c2[e0]); c2=c2+(ws*0.5)[:,None]*(ns/cnt[:,None]-c2)
    full=vn.copy(); full[ids]=c2; full/=np.maximum(np.linalg.norm(full,axis=1,keepdims=True),1e-9)
    lv=np.zeros(len(me.loops),dtype=np.int64); me.loops.foreach_get('vertex_index',lv)
    cn=np.array([tuple(n.vector) for n in me.corner_normals]); f=wn[lv][:,None]
    nn=cn*(1-f)+full[lv]*f; nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-9)
    me.normals_split_custom_set([tuple(v) for v in nn]); me.update(); log('band_normals',kname,len(act))
if os.environ.get('BANDN','1')=='1': _band_normals('Kursi_Kiri',True); _band_normals('Kursi_Kanan',False)

# ---- benang jahitan: deretan jahitan putus-putus bersih mengikuti alur (garis dari src/stitch_lines.py, titik manik tekstur -> garis halus), menempel di kulit
G3=os.environ.get('G3','1')=='1'; G3P=float(os.environ.get('G3P','0.0060')); G3L=float(os.environ.get('G3L','0.0062')); G3W=float(os.environ.get('G3W','0.0020')); G3O=float(os.environ.get('G3O','0.0045'))
if os.environ.get('STITCH','1')=='1':
    sys.path.insert(0,P+'src')
    from stitch_dashes import make_stitches, make_cross
    _sm=bpy.data.materials.new('leather_stitch'); _sm.use_nodes=True
    _b=[n for n in _sm.node_tree.nodes if n.type=='BSDF_PRINCIPLED'][0]
    _b.inputs['Base Color'].default_value=(0.80,0.74,0.58,1); _b.inputs['Roughness'].default_value=0.7; _b.inputs['Metallic'].default_value=0
    _sm.diffuse_color=(0.80,0.74,0.58,1)
    for _t,_kn,_nn in (('L','Kursi_Kiri','Jahitan_Kiri'),('R','Kursi_Kanan','Jahitan_Kanan')):
        if G3: _d=np.load(P+f'src/stitch_g4_{_t}.npz'); _ob=make_stitches(bpy.data.objects[_kn],[_d[k] for k in _d.files if k!={'L':'c19','R':'c21'}[_t]],_nn,_sm,pitch=G3P,length=G3L,width=G3W,lift=0.0011,margin=0.0008,minlen=0.002,offs=(0.0,),only=os.environ.get('G3ONLY',None))   # garis dari panduan-jahitan2.jpg (guide3_cast.py), garis ganda hampir menerus
        else: _d=np.load(P+f'src/stitch_{_t}.npz'); _ob=make_stitches(bpy.data.objects[_kn],[_d[k] for k in _d.files],_nn,_sm,length=0.0068,width=0.0036,lift=0.0014,margin=0.004,minlen=0.03,offs=(-0.0028,0.0028))
        keep.append(_ob); log('jahitan',_nn,len(_ob.data.polygons)//6)   # panduan-jahitan.jpg (versi baru)
# ---- jahitan legrest: garis tengah alur (src/stitch_legrest.py) -> dua baris jahitan putus-putus di dasar alur; tonjolan manik lama di dasar alur diratakan dulu agar tidak dobel
def _flatten_groove(kname,pls,RAD=0.0085,IT=14):
    o=bpy.data.objects[kname]; me=o.data; NV=len(me.vertices)
    co=np.zeros(NV*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
    nm=np.zeros(NV*3); me.vertices.foreach_get('normal',nm); nm=nm.reshape(-1,3)
    ps=[]
    for pl in pls:
        sg=np.linalg.norm(np.diff(pl,axis=0),axis=1); cu=np.r_[0,np.cumsum(sg)]; t=np.arange(0,cu[-1],0.002)
        ps.append(np.stack([np.interp(t,cu,pl[:,k]) for k in range(3)],1))
    ps=np.vstack(ps); dist=np.full(NV,9.0)
    for i in range(0,NV,4000):
        dd=np.linalg.norm(co[i:i+4000,None,:]-ps[None,:,:],axis=2).min(1); dist[i:i+4000]=dd
    u=np.clip(1-dist/RAD,0,1); w=u*u*(3-2*u)
    ed=np.zeros(len(me.edges)*2,dtype=np.int64); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
    deg=np.bincount(ed.ravel(),minlength=NV).astype(float)
    for _ in range(IT):
        sm=np.zeros_like(co); np.add.at(sm,ed[:,0],co[ed[:,1]]); np.add.at(sm,ed[:,1],co[ed[:,0]]); sm/=np.maximum(deg,1)[:,None]
        dn=((sm-co)*nm).sum(1); co=co+(0.5*w*dn)[:,None]*nm
    me.vertices.foreach_set('co',co.ravel()); me.update(); log('legrest ratakan',kname,int((w>0).sum()))
if os.environ.get('STITCH','1')=='1' and os.environ.get('LEGSTITCH','1')=='1':
    for _t,_kn,_nn in (('R','Footrest_Kanan_Bantalan','Jahitan_Legrest_Kanan'),('L','Footrest_Kiri_Bantalan','Jahitan_Legrest_Kiri')):
        _d=np.load(P+f'src/stitch_leg{_t}.npz'); _pl=[_d[k] for k in _d.files]
        _flatten_groove(_kn,_pl)
        if os.environ.get('LEGSMOOTH','1')=='1':
            sys.path.insert(0,P+'src'); from leg_smooth import smooth_beads; log('legrest tekstur diratakan',_kn,smooth_beads(bpy.data.objects[_kn].data))
            _ob2=bpy.data.objects[_kn]; bpy.context.view_layer.objects.active=_ob2
            try:
                bpy.ops.mesh.customdata_custom_splitnormals_clear(); log('normal kustom legrest dibuang',_kn,_ob2.data.has_custom_normals)
            except Exception as _e: log('gagal buang normal kustom',_e)
        if os.environ.get('LEGDASH','1')=='1':   # jahitan putus-putus legrest dihilangkan atas permintaan user
            if G3: _pl=[np.load(P+f'src/stitch_g4leg_{_t}.npz')[k] for k in np.load(P+f'src/stitch_g4leg_{_t}.npz').files]; _ob=make_stitches(bpy.data.objects[_kn],_pl,_nn,_sm,pitch=G3P,length=G3L,width=G3W,lift=0.0011,margin=0.0008,minlen=0.002,offs=(0.0,),only=os.environ.get('G3ONLY',None))
            else: _ob=make_stitches(bpy.data.objects[_kn],_pl,_nn,_sm,length=0.0068,width=0.0036,lift=0.0014,margin=0.004,minlen=0.03,offs=(-0.0028,0.0028))
            keep.append(_ob); log('jahitan',_nn,len(_ob.data.polygons)//6)
# ---- jahitan silang (X) di tepi list aksen (batas panel motif / list aksen) mengikuti panduan-jahitan2.jpg
if os.environ.get('XSTITCH','1')=='1':
    from stitch_dashes import border_chains
    for _kn,_nn in (('Kursi_Kiri','Jahitan_Silang_Kiri'),('Kursi_Kanan','Jahitan_Silang_Kanan'),('Footrest_Kiri_Bantalan','Jahitan_Legrest_Silang_Kiri'),('Footrest_Kanan_Bantalan','Jahitan_Legrest_Silang_Kanan')):
        _o=bpy.data.objects[_kn]
        if G3:
            _xf=P+'src/stitch_g3x%s_%s.npz'%('leg' if 'Footrest' in _kn else '','L' if 'Kiri' in _kn else 'R'); _xd=np.load(_xf); _bc=[_xd[k] for k in _xd.files]   # garis X dari panduan-jahitan2.jpg (guide3_cast.py)
            if _bc: _ox=make_cross(_o,_bc,_nn,_sm,pitch=0.0195,half=0.0090,width=0.0028,lift=0.0010,minlen=0.01,only=None); keep.append(_ox); log('silang',_nn,len(_bc),len(_ox.data.polygons)//6)
            else: log('silang kosong',_kn)
            continue
        _bc=border_chains(_o,ymax=(1.0 if 'Footrest' in _kn else 0.0))
        if not _bc: log('silang kosong',_kn); continue
        _ox=make_cross(_o,_bc,_nn,_sm,only=None); keep.append(_ox); log('silang',_nn,len(_bc),len(_ox.data.polygons)//6)
# ---- armrest Ambassador 1 & 2 dinaikkan supaya garis atasnya sejajar dengan armrest Alpha (permintaan user; dilakukan paling akhir agar ambang tinggi di langkah bahan/pelat tidak terpengaruh)
_ARMUP=float(os.environ.get('ARMUP','0.07'))
for _o in list(bpy.data.objects):
    if _o.type=='MESH' and (_o.name.startswith('ArmrestBaru_') or _o.name.startswith('Armrest3_')) and _ARMUP:
        _w=W(_o); _w[:,2]+=_ARMUP; setW(_o,_w); log('armrest dinaikkan',_o.name,_ARMUP)
# ---- armrest Alpha kanan: ujung depan dinaikkan sedikit (permintaan user) dengan memutar seluruh lengan pada engsel (y=-0,75, z=0,80) sumbu x -> pangkal tetap menempel; normal ikut berputar (transform_apply)
_RKUP=float(os.environ.get('RKANANUP','0.05'))
if _RKUP:
    import mathutils
    for _o in [x for x in bpy.data.objects if x.type=='MESH' and x.name.startswith('Handrest_Kanan_04')]:
        _ang=math.asin(_RKUP/0.85); _pv=mathutils.Vector((0,-0.75,0.80))
        bpy.ops.object.select_all(action='DESELECT'); _o.select_set(True); bpy.context.view_layer.objects.active=_o
        _o.matrix_world=mathutils.Matrix.Translation(_pv)@mathutils.Matrix.Rotation(-_ang,4,'X')@mathutils.Matrix.Translation(-_pv)@_o.matrix_world
        bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
        log('armrest Alpha kanan dinaikkan',_o.name,round(math.degrees(_ang),2),'derajat')
# ---- buang semua yang bukan bagian model baru, lalu ekspor
final={o.name for o in keep}
for o in list(bpy.data.objects):
    if o.name not in final: bpy.data.objects.remove(o,do_unlink=True)
for m in [m for m in bpy.data.materials if m.users==0]: bpy.data.materials.remove(m)
log('objek akhir',len(bpy.data.objects),'face',sum(len(o.data.polygons) for o in bpy.data.objects))
bpy.ops.export_scene.gltf(filepath=OUT,export_format='GLB',export_draco_mesh_compression_enable=True,
    export_draco_mesh_compression_level=10,export_draco_position_quantization=int(os.environ.get('QP','12')),export_draco_normal_quantization=int(os.environ.get('QN','8')),export_draco_texcoord_quantization=int(os.environ.get('QT','12')),export_draco_generic_quantization=8,export_materials='EXPORT',export_image_format='AUTO')
# nama bahan belakang dikembalikan ke nama kanonik (situs mewarnai berdasarkan nama bahan; nama ganda diperbolehkan di glTF)
import struct
_b=open(OUT,'rb').read(); _jl,_jt=struct.unpack('<II',_b[12:20]); _js=_b[20:20+_jl].decode('utf-8').replace('__back','')
_jb=_js.encode('utf-8'); _jb+=b' '*((-len(_jb))%4)
open(OUT,'wb').write(_b[:8]+struct.pack('<I',12+8+len(_jb)+(len(_b)-20-_jl))+struct.pack('<II',len(_jb),_jt)+_jb+_b[20+_jl:])
log('DONE',OUT,os.path.getsize(OUT)/1e6)
