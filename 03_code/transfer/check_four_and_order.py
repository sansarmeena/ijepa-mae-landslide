"""(1) the four single-value Jiuzhai masks; (2) image order in every decoder; (3) results if the four are left unswapped or dropped."""
import tifffile,io,contextlib,glob,os,numpy as np
from PIL import Image
src=open('corrected_l70k.py',encoding='utf-8').read().replace("os.path.abspath(__file__)","os.path.abspath('corrected_l70k.py')"); n={}
with contextlib.redirect_stdout(io.StringIO()): exec(src,n)
P,st,C,X,ood,sh,bad,w,iou=[n[k] for k in('P','st','C','X','ood','sh','bad','w','iou')]
R='../../item6_transfer/landslide70k_test_extract/'; four=np.array([x is not None and x[0]=='all0' for x in st]); print('single-value masks',four.sum())
W=420;pic=Image.new('RGB',(W*4,W))
for j,i in enumerate(np.where(four)[0]):
    b=os.path.splitext((R+P[i]).replace('/images/','/labels/'))[0]; l=np.array(Image.open(glob.glob(glob.escape(b)+'.*')[0])); print(P[i],'label values',np.unique(l),'stored share',n['gt'](C['random'])[i])
    a=tifffile.imread(R+P[i]); a=(a if a.shape[-1]<=4 else a.transpose(1,2,0))[...,:3].astype(float); lo,hi=np.percentile(a,[2,98]); a=np.clip((a-lo)/(hi-lo)*255,0,255); pic.paste(Image.fromarray(a.astype(np.uint8)).resize((W,W)),(j*W,0))
pic.save('four_masks.png')
fw=n['fw']; LB={os.path.splitext(fw(q.replace(chr(92),'/')).split('landslide70k_test_extract/')[1])[0]:q for d in('CAS','LMHLD') for q in glob.glob(R+'Landslide70K/'+d+'/**/test/labels/*',recursive=True)}
raw=[]
for p in P:
    a=np.array(Image.open(LB[os.path.splitext(fw(p).replace('/images/','/labels/'))[0]])); g=a[...,:3].mean(-1) if a.ndim==3 else a; f=float((g>128).mean()); raw.append(float((g>0).mean()) if g.max()<=1 else min(f,1-f))
raw=np.array(raw); m=0
for c in list(C.values())+list(X.values()):
    t=(c[:,:,0]+c[:,:,2])/c.sum(2); m=max(m,np.abs(t-raw[:,None]).max())
print('largest difference between raw and stored landslide share, all images, encoders and seeds: %.4f'%m)
a,b,f5=C['ijepa_gpuh2165'],C['mae_eff304k'],X['mae_eff304k']
def fx(c,k): c=c.copy(); c[k]=c[k][:,:,[1,0,3,2]]; return c
for lab,k,q in (('paper',bad,ood),('four left as stored',bad&~four,ood),('four dropped',bad,ood&~four)):
    for s,z in (('all',q),('shared',q&sh),('other',q&~sh)): print('%-20s %-7s n=%d 3v3 %s | 3v5 %s'%(lab,s,z.sum(),w(iou(fx(a,k)[z]),iou(fx(b,k)[z])),w(iou(fx(a,k)[z]),iou(fx(f5,k)[z]))))
