"""Post-hoc, descriptive: Landslide70K split into CAS and LMHLD. Site of each patch is rebuilt from the file order
used by the shard builder and accepted only if it reproduces every per-site IoU in RESULT.md."""
import numpy as np, json, glob, os, re, sys
B=os.path.dirname(os.path.abspath(__file__)); R=B+'/results_760638'
E=['mae_eff304k','dinov3_sat_vitl','eodino_rgb']
def load(e):
    z=[np.load(f,allow_pickle=False) for f in sorted(glob.glob(f'{R}/transfer/{e}/l70k_rank*.npz'))]
    k=np.concatenate([a['keys'] for a in z]);c=np.concatenate([a['counts'] for a in z]);o=np.argsort(k);return k[o],c[o]
rows=[l.rstrip('\n').split('\t') for l in open(B+'/../item6_transfer/L70K_TEST_CAS_LMHLD_MANIFEST.tsv',encoding='utf-8')]
P=[next((x for x in r if '/test/images/' in x.replace('\\','/')),None) for r in rows];P=[p.replace('\\','/') for p in P if p]
tab={}
for l in open(R+'/summary/RESULT.md',encoding='utf-8'):
    m=re.match(r'\| (CAS|LMHLD) / (.+?) \| (\d+) \| ([\d.]+) ± .*?\| ([\d.]+) ± .*?\| ([\d.]+) ±',l)
    if m: tab[(m[1],m[2].replace('（','(').replace('）',')'))]=(int(m[3]),[float(m[i]) for i in (4,5,6)])
iou=lambda s:s[...,0]/np.maximum(1,s[...,:3].sum(-1))
D={e:load(e)[1] for e in E}
for name,order in {'sorted':sorted(P),'manifest':P}.items():
    s=[tuple(p.split('/test/images/')[0].split('/')[-2:]) for p in order]
    if len(s)!=2322: print(name,'n',len(s)); continue
    bad=0
    for g,(n,v) in tab.items():
        q=np.array([x==g for x in s])
        if q.sum()!=n or any(abs(iou(D[e][q].sum(0).astype(float)).mean()-a)>1.5e-4 for e,a in zip(E,v)): bad+=1
    print(name,'sites',len(tab),'not reproduced',bad)
    if bad==0:
        s=np.array([x[0] for x in s]);y=np.array([x=='ydl_32' for x in [p.split('/test/images/')[0].split('/')[-1] for p in order]])
        gt=D[E[0]][:,0,0]+D[E[0]][:,0,2]
        for c in ['CAS','LMHLD']:
            q=(s==c)&~y; print(c,int(q.sum()),'share of landslide pixels %.2f'%(gt[q].sum()/gt[~y].sum()),{e:'%.4f +- %.4f'%(lambda v:(v.mean(),v.std(ddof=1)))(iou(D[e][q].sum(0).astype(float))) for e in E})
        break
