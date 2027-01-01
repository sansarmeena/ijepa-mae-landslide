"""I-JEPA gpuh2165 (5 decoder seeds) minus MAE eff304k (5 seeds): in-region (97.5 % CI, as the primary endpoint) and transfer
(95 % CI), Landslide70K with corrected and with original masks. Exploratory; declared in Section 10 on 2026-12-17 20:38."""
import io,contextlib,json,os,numpy as np
B=os.path.dirname(os.path.abspath(__file__)); TC=B+'/../../paper_comparison/transfer_check'
src=open(TC+'/corrected_l70k.py',encoding='utf-8').read().replace("os.path.abspath(__file__)","os.path.abspath(r'%s/corrected_l70k.py')"%TC); n={}
cwd=os.getcwd(); os.chdir(TC)
with contextlib.redirect_stdout(io.StringIO()): exec(src,n)
os.chdir(cwd); ld,fix,iou,w,ood,sh,SE,XB=[n[k] for k in('ld','fix','iou','w','ood','sh','SE','XB')]
I={d:ld(B+'/counts','ijepa_gpuh2165',d) for d in('gdcld','l70k','inregion')}; M={d:ld(XB+'results_760638/transfer','mae_eff304k',d) for d in('gdcld','l70k','inregion')}
assert I['l70k'].shape[1]==5 and M['l70k'].shape[1]==5
for s in (3,4):   # in-region counts must equal the probe's own logged final test counts
    j=json.load(open(f'{B}/probe_results/p100_s{s}.json')); t=j.get('test_final') or j.get('test') or {}
    c=I['inregion'][:,s].sum(0); print('seed',s,'probe-logged test IoU',{k:v for k,v in t.items() if k in('iou','tp','fp')} if t else sorted(j)[:12],'| counts tp,fp',int(c[0]),int(c[1]),'IoU %.4f'%(c[0]/c[:3].sum()))
F=lambda v:'%.3f ± %.3f'%(v.mean(),v.std(ddof=1))
print('in-region  I-JEPA',F(iou(I['inregion'])),' MAE',F(iou(M['inregion'])),' 5v5 97.5%:',w(iou(I['inregion']),iou(M['inregion']),.975),' 3v5:',w(iou(I['inregion'])[:3],iou(M['inregion']),.975))
print('GDCLD      I-JEPA',F(iou(I['gdcld'])),' MAE',F(iou(M['gdcld'])),' 5v5:',w(iou(I['gdcld']),iou(M['gdcld'])))
for lab,f in (('corrected',fix),('original',lambda c:c)):
    for nm,q in (('L70K all',ood),('L70K shared',ood&sh),('L70K other',ood&~sh)):
        a,b=f(I['l70k'])[q],f(M['l70k'])[q]; print('%-9s %-12s I-JEPA %s  MAE %s  5v5: %s'%(lab,nm,F(iou(a)),F(iou(b)),w(iou(a),iou(b))))
    print('%-9s I-JEPA-random L70K all (3 random seeds): %s'%(lab,w(iou(f(I['l70k'])[ood]),iou(f(n['C']['random'])[ood]))))
print('I-JEPA - random GDCLD:',w(iou(I['gdcld']),iou(ld(TC+'/counts','random','gdcld'))))
