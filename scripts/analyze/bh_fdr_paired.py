"""Apply Benjamini-Hochberg FDR correction to the 72 paired-bootstrap tests
already reported in results/paired_bootstrap_cal_select.json.

We need per-cell p-values. The bootstrap produces a two-sided CI over delta;
to get an approximate p-value, we compute 2 * min(P(delta<=0), P(delta>=0))
from the bootstrap distribution of delta_b.
"""
import json, os
import numpy as np
from scipy.stats import rankdata

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = json.load(open(os.path.join(BASE, 'results', 'paired_bootstrap_cal_select.json')))

# The per_dataset rows record delta, ci_lo, ci_hi, significant (CI excludes 0).
# To compute a proper p-value we'd need the raw bootstrap deltas; approximate:
# - If CI excludes 0, assign p = 0.05 - eps (boundary)
# - If CI includes 0, assign p = 2 * min(q where CI touches 0)
# Simpler: use a z-approximation. delta has SE = (ci_hi - ci_lo) / (2 * 1.96).
# p = 2 * Phi(-|delta| / SE)
from math import erf, sqrt

def norm_cdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))

rows = src['per_dataset']
for r in rows:
    se = (r['ci_hi'] - r['ci_lo']) / (2 * 1.96)
    if se <= 0:
        p = 1.0
    else:
        p = 2 * norm_cdf(-abs(r['delta']) / se)
    r['p_raw'] = float(p)

# BH FDR at level q = 0.05
pvals = np.array([r['p_raw'] for r in rows])
n = len(pvals)
order = np.argsort(pvals)
ranks = np.empty(n, dtype=int)
ranks[order] = np.arange(1, n + 1)
q = 0.05
# BH threshold: reject if p_(k) <= k/n * q
sorted_p = pvals[order]
thresh_passes = sorted_p <= (np.arange(1, n + 1) / n) * q
if thresh_passes.any():
    kmax = np.where(thresh_passes)[0].max()
    bh_cutoff = sorted_p[kmax]
else:
    bh_cutoff = -1

for r in rows:
    r['significant_raw'] = r['p_raw'] < 0.05
    r['significant_bh']  = r['p_raw'] <= bh_cutoff if bh_cutoff >= 0 else False

# Tally
tally = {
    'raw_wins':   sum(1 for r in rows if r['significant_raw'] and r['A_better']),
    'raw_losses': sum(1 for r in rows if r['significant_raw'] and not r['A_better']),
    'raw_ns':     sum(1 for r in rows if not r['significant_raw']),
    'bh_wins':    sum(1 for r in rows if r['significant_bh']  and r['A_better']),
    'bh_losses':  sum(1 for r in rows if r['significant_bh']  and not r['A_better']),
    'bh_ns':      sum(1 for r in rows if not r['significant_bh']),
    'bh_cutoff':  float(bh_cutoff),
    'total':      len(rows),
}
print('Paired-bootstrap FDR analysis (72 tests, BH q=0.05):')
print(f'  Raw (per-test CI excludes 0): {tally["raw_wins"]} wins / {tally["raw_losses"]} losses / {tally["raw_ns"]} n.s.')
print(f'  BH-adjusted (FDR control)    : {tally["bh_wins"]} wins / {tally["bh_losses"]} losses / {tally["bh_ns"]} n.s.')
print(f'  BH p-threshold: {bh_cutoff:.4f}' if bh_cutoff >= 0 else '  BH: no tests pass')

# Save
out = {'tally': tally, 'per_dataset': rows}
json.dump(out, open(os.path.join(BASE, 'results', 'paired_bootstrap_fdr.json'), 'w'),
          indent=2, default=float)
print('\nSaved: results/paired_bootstrap_fdr.json')
