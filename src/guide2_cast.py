# Panduan jahitan dari FOTO (panduan-sandaran.jpeg, panduan-legrest.jpeg): garis hasil telusur manual (koordinat piksel foto, separuh kiri; separuh kanan = cermin)
# dipetakan ke tiap panel pola 3D lewat topeng panel (_tmp_g2_panel.npy) pada gambar panduan, lalu ditembak ke permukaan dengan kamera hasil fit (_tmp_cam2.npy).
# Keluaran: src/stitch_{seat,back,backx,leg,legx}_{L,R}.npz  (seat = dudukan lama z<=1.06, back/leg = garis ganda, *x = jahitan silang tepi aksen)
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
P='C:/Users/LENOVO LOQ/Projects/alldila-jok-simulator/'
W,H=1355,1607
mask=np.load(P+'_tmp_g2_panel.npy')
def interp(tab,y):
    t=np.array(tab,float); return np.interp(y,t[:,0],t[:,1])
# ---------- sandaran (foto 900x1600)
def cxb(y): return np.interp(y,[640,800],[452,441])
LPB=[(376,258),(392,225),(412,195),(440,172),(480,155),(530,145),(590,139),(645,138),(665,148),(740,185),(820,185),(855,175),(910,165),(1000,148),(1050,135),(1110,130),(1170,150),(1195,200),(1205,255),(1290,255)]
YB=[(376,322),(665,505),(1195,795),(1290,835)]
BACK=[
 ([(440,376),(350,375),(300,375),(262,378),(228,392),(198,412),(175,440),(158,480),(147,530),(141,590),(139,645)],True,0.965),
 ([(190,406),(225,432),(258,462),(292,497),(318,532),(332,572),(336,615),(336,665),(334,720),(333,780),(331,850),(329,930),(327,1000),(326,1040),(332,1080),(350,1112),(364,1136)],True,1),
 ([(426,376),(426,420),(426,500),(426,600),(424,640),(418,665),(405,695),(365,740),(330,795),(300,830),(267,872),(252,890)],True,1),
 ([(440,697),(405,735),(365,770),(335,800),(300,835),(267,910)],True,1),
 ([(440,865),(405,905),(372,945),(345,985),(330,1000),(305,1030),(270,1070),(255,1090)],True,1),
 ([(437,1050),(400,1095),(365,1135),(340,1165),(305,1210),(268,1255),(255,1275)],True,1),
 ([(444,697),(444,780),(444,860),(444,950),(444,1010),(444,1050)],False,1),
]
BACKX=[[(150,668),(185,740),(185,820),(175,855),(165,910),(148,1000),(135,1050),(130,1110),(150,1170),(200,1195),(255,1202)]]
# ---------- legrest (foto 1600x900)
CXL=742
LPL=[(65,466),(214,466),(224,405),(245,352),(288,327),(350,319),(420,321),(500,327),(580,335),(650,342),(720,350),(775,360),(880,400)]
YL=[(65,1170),(214,1262),(245,1300),(880,1590)]
LEG=[
 ([(740,140),(705,128),(680,100),(650,72),(625,66),(595,78),(578,110),(572,160),(571,230),(571,330),(572,440),(573,500),(578,560),(580,620),(582,680),(580,740),(570,790),(550,830),(535,870),(528,888)],True,1),
 ([(470,80),(515,145),(565,200),(605,250),(655,300),(700,345),(738,372)],True,1),
 ([(742,140),(742,200),(742,300),(742,372),(743,450),(744,540),(745,620)],False,1),
 ([(460,305),(490,345),(530,390),(575,445),(605,485),(650,525),(700,578),(745,620)],True,1),
 ([(459,330),(500,375),(545,420),(578,462),(610,505),(645,545),(680,590),(700,625),(712,660),(714,720),(715,800),(717,880)],True,1),
]
LEGX=[[(455,216),(405,222),(352,245),(327,288),(319,350),(321,420),(327,500),(335,580),(342,650),(350,720),(360,775)]]
def extents(y0,y1,xr):
    out={}
    for y in range(y0,y1+1):
        xs=np.nonzero(mask[y,xr[0]:xr[1]])[0]+xr[0]
        if len(xs)==0: continue
        seg=np.split(xs,np.nonzero(np.diff(xs)>3)[0]+1); s=max(seg,key=len); out[y]=(s[0],s[-1])
    ys=np.array(sorted(out)); L=np.array([out[y][0] for y in ys],float); R=np.array([out[y][1] for y in ys],float)
    k=9; ker=np.ones(k)/k
    L=np.convolve(np.pad(L,(k//2,k//2),mode='edge'),ker,'valid'); R=np.convolve(np.pad(R,(k//2,k//2),mode='edge'),ker,'valid')
    return ys,L,R
def mapchains(chains,LP,YM,cxf,ext):
    ys,L,R=ext; res=[]
    for pts,mirror,sh in chains:
        for sgn in ((1,-1) if mirror else (1,)):
            out=[]
            for (x,y) in pts:
                ym=float(interp(YM,y))
                if ym<ys[0] or ym>ys[-1]: out.append(None); continue
                cx=cxf(y); dl=cx-interp(LP,y); u=(cx-x)/dl
                u=np.clip(u,-1.2,1.2)*sh
                Lm=np.interp(ym,ys,L); Rm=np.interp(ym,ys,R); c=(Lm+Rm)/2; hw=(Rm-Lm)/2
                out.append((c-sgn*u*hw,ym))
            cur=[]
            for p in out+[None]:
                if p is None:
                    if len(cur)>1: res.append(np.array(cur))
                    cur=[]
                else: cur.append(p)
    return res
def resample(c,step=4.0):
    c=np.array(c,float); sg=np.linalg.norm(np.diff(c,axis=0),axis=1); cu=np.r_[0,np.cumsum(sg)]; n=max(int(cu[-1]/step),2); t=np.linspace(0,cu[-1],n+1)
    p=np.stack([np.interp(t,cu,c[:,0]),np.interp(t,cu,c[:,1])],1)
    for _ in range(2): p[1:-1]=0.25*p[:-2]+0.5*p[1:-1]+0.25*p[2:]
    return p
bpy.ops.wm.open_mainfile(filepath=P+'SEATS ALLDILA UPDATE 2.blend')
pcam=np.load(P+'_tmp_cam2.npy')
def cam(p):
    f,D,th,tx,ty,tz,roll=p
    T=np.array([tx,ty,tz]); dirv=np.array([0,np.cos(th),-np.sin(th)]); Cc=T-D*dirv
    fw=dirv; rt=np.cross(fw,[0,0,1.]); rt/=np.linalg.norm(rt); up=np.cross(rt,fw)
    cr,sr=np.cos(roll),np.sin(roll); return Cc,cr*rt+sr*up,-sr*rt+cr*up,fw
Cc,rt,up,fw=cam(pcam); f=pcam[0]
def bvh(n):
    o=bpy.data.objects[n]; M=np.array(o.matrix_world); me=o.data
    v=np.zeros(len(me.vertices)*3); me.vertices.foreach_get('co',v); v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
    me.calc_loop_triangles(); t=np.zeros(len(me.loop_triangles)*3,np.int64); me.loop_triangles.foreach_get('vertices',t)
    return BVHTree.FromPolygons([tuple(x) for x in v.tolist()],[tuple(x) for x in t.reshape(-1,3).tolist()])
B={'seatL':bvh('Mesh_0.001'),'seatR':bvh('Mesh_0.003'),'footL':bvh('Footrest_Kiri_Bantalan.002'),'footR':bvh('Footrest_Kiri_Bantalan.001')}
def cast(c2,key,J=0.04):
    pts=[]
    for (u,v) in c2:
        d=fw+((u-W/2)/f)*rt-((v-H/2)/f)*up; d/=np.linalg.norm(d)
        h=B[key].ray_cast(Vector(Cc.tolist()),Vector(d.tolist()))
        pts.append(None if h[0] is None else np.array(h[0]))
    segs=[];cur=[]
    for p in pts+[None]:
        if p is None or (cur and np.linalg.norm(p-cur[-1])>J):
            if len(cur)>=4: segs.append(np.array(cur))
            cur=[] if p is None else [p]
        else: cur.append(p)
    return segs
def save(name,ch):
    np.savez(P+f'src/{name}.npz',**{f'c{i}':c for i,c in enumerate(ch)})
    print('SAVE',name,len(ch),round(sum(np.linalg.norm(np.diff(c,axis=0),axis=1).sum() for c in ch),2))
def clipz(ch,zmax=1.06):
    out=[]
    for c in ch:
        cur=[]
        for p in c:
            if p[2]<=zmax: cur.append(p)
            else:
                if len(cur)>3: out.append(np.array(cur))
                cur=[]
        if len(cur)>3: out.append(np.array(cur))
    return out
for side in ('L','R'):
    old=np.load(P+f'src/stitch_old_{side}.npz'); save(f'stitch_seat_{side}',clipz([old[k] for k in old.files]))
    eb=extents(322,835,(240,640) if side=='L' else (770,1150))
    ch=[resample(c) for c in mapchains(BACK,LPB,YB,cxb,eb)]
    cx_=[resample(c) for c in mapchains([(p,True,0.93) for p in BACKX],LPB,YB,cxb,eb)]
    save(f'stitch_back_{side}',[s for c in ch for s in cast(c,'seat'+side)]); save(f'stitch_backx_{side}',[s for c in cx_ for s in cast(c,'seat'+side)])
    el=extents(1170,1590,(200,620) if side=='L' else (780,1230))
    cl=[resample(c) for c in mapchains(LEG,LPL,YL,lambda y:CXL,el)]
    cxl=[resample(c) for c in mapchains([(p,True,0.93) for p in LEGX],LPL,YL,lambda y:CXL,el)]
    save(f'stitch_leg_{side}',[s for c in cl for s in cast(c,'foot'+side)]); save(f'stitch_legx_{side}',[s for c in cxl for s in cast(c,'foot'+side)])
