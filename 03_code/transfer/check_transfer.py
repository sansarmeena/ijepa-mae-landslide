"""Post-hoc checks of the transfer endpoint, from saved pixel counts only.
1) reproduces Table 5; 2) primary contrast with the two later MAE seeds (exploratory); 3) Landslide70K without the sites
that share an earthquake with GDCLD. Site of each patch: file order of the shard builder (checked in l70k_by_collection.py)."""
import numpy as np, glob, os
from scipy import stats
B=os.path.dirname(os.path.abspath(__file__)); X=B+'/../../external_baselines/results_760638/transfer/'
P=sorted({l.split('\t')[0].replace('\\','/') for l in open(B+'/../../item6_transfer/L70K_TEST_CAS_LMHLD_MANIFEST.tsv',encoding='utf-8') if '/test/images/' in l.replace('\\','/')})
assert len(P)==2322; col=np.array([p.split('/')[1] for p in P]); site=np.array([p.split('/')[2] for p in P])
def ld(root,e,d):
    t=[]                                                         # random: one file group per seed
    for g in sorted({os.path.basename(f).split('_rank')[0] for f in glob.glob(f'{root}/{e}/{d}*_rank*.npz')}):
        z=[np.load(f) for f in sorted(glob.glob(f'{root}/{e}/{g}_rank*.npz'))]
        k=np.concatenate([a['keys'] for a in z]);c=np.concatenate([a['counts'] for a in z]);o=np.argsort(k);t.append(c[o])
    return np.concatenate(t,1)
iou=lambda c:(lambda s:s[:,0]/s[:,:3].sum(1))(c.sum(0).astype(float))
def w(a,b,conf=.95):
    va,vb=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b);d=a.mean()-b.mean();df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));h=stats.t.ppf(1-(1-conf)/2,df)*(va+vb)**.5
    return f'{d:+.3f} [{d-h:+.3f}, {d+h:+.3f}]'
E=['ijepa_gpuh2165','ijepa_gpuh1935','ijepa_samplematch162k','mae_eff304k','mae_eff226k','jepafv_162k','mae_matched','mae_matched_162k','random']
C={(e,d):ld(B+'/counts',e,d) for e in E for d in('gdcld','l70k')}
m5={d:ld(X,'mae_eff304k',d) for d in('gdcld','l70k')}
for d in m5: assert (m5[d][:,:3]==C['mae_eff304k',d]).all()
ood=site!='ydl_32'
CASs=np.array([s.startswith(('Hokkaido','Jiuzhai','Moxi','Tiburon')) for s in site])&(col=='CAS'); jz=np.isin(site,['jzg_128','bhd_128']); sh=CASs|jz
f=lambda v:f'{v.mean():.3f} ± {v.std(ddof=1):.3f}'
S={'GDCLD':None,'L70K out-of-domain':ood,'L70K, events shared with GDCLD':ood&sh,'L70K, other events':ood&~sh}
for n,q in S.items():
    d='gdcld' if q is None else 'l70k'; g=lambda c:iou(c if q is None else c[q])
    print(f'\n{n} (n={17729 if q is None else int(q.sum())})')
    for e in E: print('  %-24s'%e,f(g(C[e,d])),np.round(g(C[e,d]),3))
    print('  mae_eff304k, 5 seeds    ',f(g(m5[d])),np.round(g(m5[d]),3))
    a=g(C['ijepa_gpuh2165',d]); print('  I-JEPA - MAE, registered (3 v 3):',w(a,g(C['mae_eff304k',d])),'| 3 v 5:',w(a,g(m5[d])),'| I-JEPA - random:',w(a,g(C['random',d])))
import json
R=B+'/../../preprint_compare/probe_results_v3/'
def inr(e,s): return json.load(open(R+f'{e}/p100_s{s}.json'))['test_final']['iou']
a=np.array([inr('ijepa_gpuh2165',s) for s in range(3)]);b=np.array([inr('mae_eff304k',s) for s in range(3)]+[json.load(open(B+f'/../../external_baselines/results_760638/probe_results/mae_eff304k/p100_s{s}.json'))['test_final']['iou'] for s in(3,4)])
print('\nIn-region p100: 3 v 3',w(a,b[:3],.975),'| 3 v 5 (97.5 %)',w(a,b,.975),f(b))
