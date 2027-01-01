"""Does the per-image minority rule of the Landslide70K builder label any image the wrong way round?
Within a site the label coding is one convention; images whose minority colour differs from the site's are suspects."""
import glob,os,sys,collections,numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
R=sys.argv[1]; D=collections.defaultdict(list)
for p in sorted(glob.glob(R+'/**/test/labels/*',recursive=True)):
    a=np.array(Image.open(p)); g=a[...,:3].mean(-1) if a.ndim==3 else a
    ds=p.replace('\\','/').split('/test/')[0].split('/')[-2:]
    D[tuple(ds)].append((float((g>128).mean()) if g.max()>1 else -float((g>0).mean())-1e-9,os.path.basename(p)))
tot=0
for k,v in sorted(D.items()):
    w=np.array([x[0] for x in v]); z=w[w>=0]; n=(z>.5).sum(); s=(z<=.5).sum()
    print(k,'n',len(v),'| 0/255 coded:',len(z),'white>50%:',int(n),'white<=50%:',int(s),'| of these exactly 0 white:',int((z==0).sum()),'| 0/1 coded:',int((w<0).sum()),'| white median %.2f'%(np.median(z) if len(z) else np.nan)); tot+=len(v)
print(tot)
