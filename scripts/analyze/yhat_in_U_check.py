"""Empirical sanity: on cal-selected runs, fraction of test samples with argmax ∈ U(x).
If this is ~100%, the theorem's 'ŷ ∈ U a.s.' condition is met and argmax-anchored
projection is coverage-preserving.
"""
import os, sys, json, numpy as np
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, 'scripts', 'analyze'))
from conformal_pll import build_interval, compute_threshold
from conformal_cal_select import load_configs, DATASETS, ALL

records = []
for ds, bb, disp in DATASETS:
    for m in ALL:
        cfgs = load_configs(ds, bb, m)
        if not cfgs: continue
        # use main cal-selected protocol, seed=0, alpha=0.1
        N = len(cfgs[0][2])
        rng = np.random.default_rng(0)
        idx = rng.permutation(N)
        n1, n2 = N // 3, 2 * N // 3
        cal_thr, cal_sel, tst = idx[:n1], idx[n1:n2], idx[n2:]
        best_sel, best_cfg = np.inf, None
        for (name, probs, labels, hp) in cfgs:
            thr = compute_threshold(probs[cal_thr], labels[cal_thr], 0.1, 'ordinal')
            iv = build_interval(probs[cal_sel], thr, 'ordinal')
            sz = float((iv[:, 1] - iv[:, 0] + 1).mean())
            if sz < best_sel:
                best_sel = sz
                best_cfg = (probs, labels, thr)
        probs, labels, thr = best_cfg
        yhat = np.argmax(probs[tst], axis=1)
        iv = build_interval(probs[tst], thr, 'ordinal')
        lo, hi = iv[:, 0], iv[:, 1]
        yhat_in_U = ((yhat >= lo) & (yhat <= hi)).mean()
        records.append({'ds': disp, 'method': m, 'yhat_in_U': float(yhat_in_U),
                        'n_test': len(tst)})

# Summary
n = len(records)
overall = np.mean([r['yhat_in_U'] for r in records])
min_cell = min(records, key=lambda r: r['yhat_in_U'])
print(f'Cells evaluated: {n}')
print(f'Mean fraction of test samples with argmax in U: {overall:.4f}')
print(f'Min cell: {min_cell["method"]} on {min_cell["ds"]} = {min_cell["yhat_in_U"]:.4f} '
      f'(n_test={min_cell["n_test"]})')
print(f'Cells with yhat_in_U < 1.0:')
below = [r for r in records if r['yhat_in_U'] < 1.0]
print(f'  count: {len(below)} / {n}')
for r in sorted(below, key=lambda x: x['yhat_in_U'])[:10]:
    print(f'  {r["method"]:12s} {r["ds"]:10s}: {r["yhat_in_U"]:.4f}')

out = os.path.join(BASE, 'results', 'yhat_in_U_check.json')
json.dump(records, open(out, 'w'), indent=2)
print(f'\nSaved: {out}')
