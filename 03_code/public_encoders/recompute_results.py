"""Independent recomputation from the pixel counts; shares no code with summarise_ext.py."""
import numpy as np, json, glob, os
from scipy import stats
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'results_760638')
E=['mae_eff304k','dinov3_sat_vitl','eodino_rgb']; J=json.load(open(R+'/summary/result.json'))
def load(e,d):
    z=[np.load(f,allow_pickle=False) for f in sorted(glob.glob(f'{R}/transfer/{e}/{d}_rank*.npz'))]
    k=np.concatenate([a['keys'] for a in z]);c=np.concatenate([a['counts'] for a in z]);o=np.argsort(k);return k[o],c[o]
iou=lambda s:s[...,0]/(s[...,0]+s[...,1]+s[...,2])
G={}
for d in ['inregion','gdcld','l70k']:
    for e in E:
        k,c=load(e,d);G[e,d]=(k,c);v=iou(c.sum(0).astype(float))
        assert len(set(k))==len(k) and (k==G[E[0],d][0]).all()
        assert ((c[...,0]+c[...,2])==(G[E[0],d][1][:,:1,0]+G[E[0],d][1][:,:1,2])).all()
        s=c.sum(0);area=(s[:,0]+s[:,1])/(s[:,0]+s[:,2])
        print(d,e,len(k),np.round(v,4),'mean %.4f sd %.4f'%(v.mean(),v.std(ddof=1)),'pred/true area',np.round(area,2))
    print()
for e in E[1:]:
    for d in ['inregion','gdcld','l70k']:
        a=iou(G[e,d][1].sum(0).astype(float));b=iou(G[E[0],d][1].sum(0).astype(float))
        va,vb=a.var(ddof=1)/5,b.var(ddof=1)/5;df=(va+vb)**2/(va**2/4+vb**2/4);h=stats.t.ppf(.9875,df)*(va+vb)**.5
        print(f'{e} {d}: D {a.mean()-b.mean():+.4f} CI {a.mean()-b.mean()-h:+.4f} to {a.mean()-b.mean()+h:+.4f}', '(l70k here includes ydl_32)' if d=='l70k' else '')
print('\nGDCLD per source tile: share of landslide pixels and IoU (mean of seeds)')
k=G[E[0],'gdcld'][0];t=np.array([x.split('_')[0] for x in k]);c0=G[E[0],'gdcld'][1];gt=c0[:,0,0]+c0[:,0,2]
u=sorted(set(t),key=lambda x:-gt[t==x].sum());print(len(u),'tiles')
for x in u[:12]:
    print(x,(t==x).sum(),'%.3f'%(gt[t==x].sum()/gt.sum()),[round(float(np.nanmean(iou(G[e,'gdcld'][1][t==x].sum(0).astype(float)))),3) for e in E])
print('RESULT.json keys',list(J))
