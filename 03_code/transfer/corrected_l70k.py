"""Landslide70K (CAS + LMHLD) with the inverted labels corrected. Black = landslide in both sources. The builder took the
minority colour, so images with more than 50 % landslide (or all landslide) got inverted masks. Swapping the classes in the
saved counts is exact: tp<->fp, fn<->tn."""
import numpy as np, glob, os, sys
from scipy import stats
B=os.path.dirname(os.path.abspath(__file__)); XB=B+'/../../external_baselines/'; sys.path.insert(0,XB+'code')
import summarise_ext as SE
P=sorted({l.split('\t')[0].replace('\\','/') for l in open(B+'/../../item6_transfer/L70K_TEST_CAS_LMHLD_MANIFEST.tsv',encoding='utf-8') if '/test/images/' in l.replace('\\','/')})
fw=lambda s:s.replace('（','(').replace('）',')')
sus={os.path.splitext(fw(a.split('\t')[0]))[0].replace('/labels/','/images/'):(a.split('\t')[1],float(a.split('\t')[2])) for a in open(B+'/suspects.tsv',encoding='utf-8') if '/CAS/' in a or '/LMHLD/' in a}
st=[sus.get(os.path.splitext(fw(p))[0]) for p in P]; bad=np.array([x is not None for x in st]); assert bad.sum()==len(sus),(bad.sum(),len(sus))
site=np.array([p.split('/')[2] for p in P]); col=np.array([p.split('/')[1] for p in P]); ood=site!='ydl_32'
sh=np.array([s.startswith(('Hokkaido','Jiuzhai','Moxi','Tiburon')) for s in site])&(col=='CAS')|np.isin(site,['jzg_128','bhd_128'])
def ld(root,e,d='l70k'):
    t=[]
    for g in sorted({os.path.basename(f).split('_rank')[0] for f in glob.glob(f'{root}/{e}/{d}*_rank*.npz')}):
        z=[np.load(f) for f in sorted(glob.glob(f'{root}/{e}/{g}_rank*.npz'))]
        k=np.concatenate([a['keys'] for a in z]);c=np.concatenate([a['counts'] for a in z]);t.append(c[np.argsort(k)])
    return np.concatenate(t,1)
def fix(c): c=c.copy(); c[bad]=c[bad][:,:,[1,0,3,2]]; return c
iou=lambda c:(lambda s:s[:,0]/s[:,:3].sum(1))(c.sum(0).astype(float))
E=['ijepa_gpuh2165','ijepa_gpuh1935','ijepa_samplematch162k','mae_eff304k','mae_eff226k','jepafv_162k','mae_matched','mae_matched_162k','random']
C={e:ld(B+'/counts',e) for e in E}; X={e:ld(XB+'results_760638/transfer',e) for e in ('mae_eff304k','dinov3_sat_vitl','eodino_rgb')}
gt=lambda c:(c[:,0,0]+c[:,0,2])/c[:,0].sum(1)
g=gt(C['random']); d=[abs(g[i]-st[i][1]) for i in np.where(bad)[0]]
print('suspect images',int(bad.sum()),'in the 2,025:',int((bad&ood).sum()),'| stored mask share equals the raw white share, largest difference %.4f'%max(d))
print('landslide share of the 2,025: before %.3f after %.3f'%(g[ood].mean(),gt(fix(C['random']))[ood].mean()),'| affected images hold %.0f %% of the corrected landslide pixels'%(100*(gt(fix(C['random']))*(bad))[ood].sum()/gt(fix(C['random']))[ood].sum()))
F=lambda v:'%.3f ± %.3f'%(v.mean(),v.std(ddof=1))
def w(a,b,conf=.95): r=SE.welch(list(a),list(b),conf); return '%+.3f [%+.3f, %+.3f]'%(r['diff'],r['ci_low'],r['ci_high'])
for n,q in {'all out-of-domain':ood,'shared earthquakes':ood&sh,'other events':ood&~sh,'ydl_32':~ood}.items():
    print(f'\n== {n}, n={int(q.sum())}, inverted {int((q&bad).sum())}   stored -> corrected')
    for e in E: print('  %-24s %s -> %s'%(e,F(iou(C[e][q])),F(iou(fix(C[e])[q]))))
    for e in X: print('  %-24s %s -> %s  (5 seeds)'%(e,F(iou(X[e][q])),F(iou(fix(X[e])[q]))))
    a,b=C['ijepa_gpuh2165'],C['mae_eff304k'];f5=X['mae_eff304k']
    print('  I-JEPA - MAE 3v3:',w(iou(a[q]),iou(b[q])),'->',w(iou(fix(a)[q]),iou(fix(b)[q])),'| 3v5:',w(iou(a[q]),iou(f5[q])),'->',w(iou(fix(a)[q]),iou(fix(f5)[q])))
    print('  I-JEPA - random:',w(iou(fix(a)[q]),iou(fix(C['random'])[q])),'| MAE - random:',w(iou(fix(b)[q]),iou(fix(C['random'])[q])))
print('\n== frozen rule of the public-encoder test')
gd={e:list(iou(ld(XB+'results_760638/transfer',e,'gdcld'))) for e in X}
for lab,f in (('stored',lambda c:c),('corrected',fix)):
    r=SE.decide({e:{'gdcld':gd[e],'l70k_ood':list(iou(f(X[e])[ood]))} for e in X}); print(lab,r['text'],'| Stage 2:',r['stage2_encoders'])
    for e in SE.NEW: print('   ',e,{k:round(v,4) for k,v in r['contrasts'][e]['l70k_ood'].items()})
