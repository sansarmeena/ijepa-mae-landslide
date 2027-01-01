# Recomputes the plan's numbers from the saved probe results and the Welch formula.
import json,glob,statistics as st
from scipy import stats
v=[json.load(open(f))['fit_seconds']/3600 for f in glob.glob('../preprint_compare/probe_results_v3/*/*_s[0-2].json')]
print('probes',len(v),'fit h median',round(st.median(v),2),'max',round(max(v),2))
r=[json.load(open(f'../preprint_compare/probe_results_v3/random/p100_s{s}.json'))['test_final'] for s in range(3)]
print('random p100',round(st.mean(x['iou'] for x in r),3))
for a,b in((3,3),(5,5)): print(a,b,round(stats.t.ppf(.9875,a+b-2)*(.035**2/a+.035**2/b)**.5,3))
print('GPU-h',7*8,5*8,6*8,18*8,'wall h',18/2*4)
