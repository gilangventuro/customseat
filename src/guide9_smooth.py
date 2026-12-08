# Haluskan goyangan kecil (+-2-4 mm) pada garis jahitan hasil penelusuran panduan: pelicinan Laplace, sudut tajam (>30 derajat) & ujung garis dikunci
# Dijalankan dari akhir src/guide3_cast.py (memakai np, P).
def _smooth(c,it=8):
    n=len(c)
    if n<9: return c
    c=c.copy(); k=3; fix=np.zeros(n,bool); fix[:2]=fix[-2:]=True
    for i in range(k,n-k):
        a=c[i]-c[i-k]; b=c[i+k]-c[i]; na,nb=np.linalg.norm(a),np.linalg.norm(b)
        if na>1e-9 and nb>1e-9 and np.dot(a,b)/(na*nb)<np.cos(np.radians(30)): fix[max(0,i-1):i+2]=True
    for _ in range(it):
        d=0.5*c[1:-1]+0.25*(c[:-2]+c[2:]); m=~fix[1:-1]; c[1:-1][m]=d[m]
    return c
for _pre in ('g4','g4leg'):
    for _sd in 'LR':
        _f=P+f'src/stitch_{_pre}_{_sd}.npz'; _z=np.load(_f); _o={k:_smooth(_z[k]) for k in _z.files}; np.savez(_f,**_o); print('SMOOTH',_pre,_sd,len(_o))
