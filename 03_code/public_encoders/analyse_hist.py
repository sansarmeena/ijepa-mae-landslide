"""Applies METHOD.md to the margin histograms. Stops unless cut-off 0 reproduces the saved pixel counts exactly."""
import numpy as np, glob, os, json, sys
from scipy import stats
H0=os.path.dirname(os.path.abspath(__file__)); R=H0+'/../results_760638'; sys.path.insert(0,H0+'/..')
E=['mae_eff304k','dinov3_sat_vitl','eodino_rgb']
P=sorted({l.split('\t')[0].replace('\\','/') for l in open(H0+'/../../item6_transfer/L70K_TEST_CAS_LMHLD_MANIFEST.tsv',encoding='utf-8') if '/test/images/' in l.replace('\\','/')})
assert len(P)==2322                                # same order as the shard builder (checked in l70k_by_collection.py)
col=np.array([p.split('/')[1] for p in P]); site=np.array([p.split('/')[2] for p in P])
def rd(e,d,key='total'):
    z=[np.load(f) for f in sorted(glob.glob(f'{H0}/hist/{e}/{d}_rank*.npz'))]; assert len(z)==2
    if key=='total': return sum(a['total'] for a in z)
    k=np.concatenate([a['keys'] for a in z]);h=np.concatenate([a['hist'] for a in z]);return h[np.argsort(k)].astype(np.int64)
def saved(e,d):
    z=[np.load(f) for f in sorted(glob.glob(f'{R}/transfer/{e}/{d}_rank*.npz'))]
    k=np.concatenate([a['keys'] for a in z]);c=np.concatenate([a['counts'] for a in z]);return c[np.argsort(k)]
EDG=np.load(glob.glob(H0+'/hist/*/l70k_rank0.npz')[0])['edges']; z0=int(np.where(EDG==0)[0][0])
def curve(h):                                     # h[2,NB]; entry i = cut-off edges[i], predicted = bins > i
    s=h[:,::-1].cumsum(1)[:,::-1]; fp,tp=s[0,1:],s[1,1:]; n=h[1].sum(); iou=tp/np.maximum(1,fp+n)
    t=np.r_[0,h[1,::-1].cumsum()];f=np.r_[0,h[0,::-1].cumsum()]; pr=t[1:]/np.maximum(1,t[1:]+f[1:]); return iou,tp,fp,n,float((np.diff(t)/n*pr).sum())
D={}
for e in E:
    er=rd(e,'erval'); g=rd(e,'gdcld'); l=rd(e,'l70k','hist'); cg,cl=saved(e,'gdcld').sum(0),saved(e,'l70k')
    f=lambda h:np.stack([h[...,1,z0+1:].sum(-1),h[...,0,z0+1:].sum(-1),h[...,1,:z0+1].sum(-1),h[...,0,:z0+1].sum(-1)],-1)
    assert (f(g)==cg).all() and (f(l)==cl).all(), f'{e}: cut-off 0 does not reproduce the saved counts'
    S={'GDCLD':g,'L70K':l[site!='ydl_32'].sum(0),'L70K CAS':l[col=='CAS'].sum(0),'L70K LMHLD':l[(col=='LMHLD')&(site!='ydl_32')].sum(0)}
    for s in range(5):
        ie=curve(er[s])[0]; c=int(ie.argmax())
        for n,h in S.items():
            i,tp,fp,m,ap=curve(h[s]); b=int(i.argmax())
            D.setdefault((e,n),[]).append(dict(iou0=i[z0],iou_er=i[c],iou_best=i[b],cut_er=float(EDG[c]),cut_best=float(EDG[b]),ap=ap,prev=m/h[s].sum(),
              area0=(tp+fp)[z0]/m,area_er=(tp+fp)[c]/m,area_best=(tp+fp)[b]/m,erval0=ie[z0],erval_best=ie[c]))
print('GATE_OK: cut-off 0 reproduces every saved pixel count\n')
v=lambda e,n,k:np.array([x[k] for x in D[e,n]],float); F=lambda a:'%.3f ± %.3f'%(a.mean(),a.std(ddof=1))
print('ER validation IoU at 0 / best:',{e:(F(v(e,'GDCLD','erval0')),F(v(e,'GDCLD','erval_best'))) for e in E}); print('ER cut-offs (logit margin):',{e:v(e,'GDCLD','cut_er').round(2).tolist() for e in E},'\n')
print('| Set | Encoder | IoU at 0 | IoU, ER cut-off | IoU, best possible | AP | share | area at 0 / ER / best | best cut-offs | reading |\n|'+'---|'*10)
for n in ['GDCLD','L70K','L70K CAS','L70K LMHLD']:
    for e in E:
        a,b,c=[v(e,n,k) for k in('iou0','iou_er','iou_best')]; g1,g2=(b-a).mean(),(c-a).mean()
        rd_='A only the cut-off' if g1>=.05 else 'B not fixable from ER' if g2>=.05 else 'C not the cut-off'
        print(f"| {n} | {e} | {F(a)} | {F(b)} ({g1:+.3f}) | {F(c)} ({g2:+.3f}) | {F(v(e,n,'ap'))} | {v(e,n,'prev')[0]:.3f} | {v(e,n,'area0').mean():.2f} / {v(e,n,'area_er').mean():.2f} / {v(e,n,'area_best').mean():.2f} | {v(e,n,'cut_best').round(1).tolist()} | {rd_} |")
print('\n| New minus MAE | Set | measure | D | 97.5 % CI |\n|---|---|---|---|---|')
for e in E[1:]:
    for n in ['GDCLD','L70K','L70K CAS','L70K LMHLD']:
        for k in ('iou0','iou_er','iou_best','ap'):
            a,b=v(e,n,k),v(E[0],n,k);va,vb=a.var(ddof=1)/5,b.var(ddof=1)/5;df=(va+vb)**2/(va**2/4+vb**2/4);h=stats.t.ppf(.9875,df)*(va+vb)**.5;d=a.mean()-b.mean()
            print(f'| {e} | {n} | {k} | {d:+.3f} | {d-h:+.3f} to {d+h:+.3f} |')
json.dump({f'{e}|{n}':x for (e,n),x in D.items()},open(H0+'/threshold_result.json','w'),indent=1,default=float)
