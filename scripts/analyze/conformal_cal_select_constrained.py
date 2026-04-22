"""Coverage-constrained cal-selection variant.

For each (method, dataset), pick the config that minimises cal-sel interval size
*subject to* cal-sel coverage >= 1 - alpha - 1/(n+1).

Report final-test size and coverage, and compare with unconstrained selection.
"""
import json, os, sys
import numpy as np
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, 'scripts', 'analyze'))
from conformal_pll import build_interval, compute_threshold
from conformal_cal_select import load_configs, DATASETS, ALL

ALPHA = 0.1
SEED = 0


def eval_cfg(probs, labels, thr, idx):
    iv = build_interval(probs[idx], thr, 'ordinal')
    lo, hi = iv[:, 0], iv[:, 1]
    cov = float(((labels[idx] >= lo) & (labels[idx] <= hi)).mean())
    sz = float((hi - lo + 1).mean())
    return sz, cov


out_rows = []
for ds, bb, disp in DATASETS:
    for m in ALL:
        cfgs = load_configs(ds, bb, m)
        if not cfgs:
            continue
        N = len(cfgs[0][2])
        rng = np.random.default_rng(SEED)
        idx = rng.permutation(N)
        n1, n2 = N // 3, 2 * N // 3
        cal_thr_i, cal_sel_i, tst_i = idx[:n1], idx[n1:n2], idx[n2:]

        # For each config compute cal-sel (size, cov), then pick constrained
        cov_floor = 1 - ALPHA - 1 / (n2 - n1 + 1)

        cfg_evals = []
        for name, probs, labels, hp in cfgs:
            thr = compute_threshold(probs[cal_thr_i], labels[cal_thr_i],
                                    ALPHA, 'ordinal')
            sz_sel, cov_sel = eval_cfg(probs, labels, thr, cal_sel_i)
            sz_fin, cov_fin = eval_cfg(probs, labels, thr, tst_i)
            cfg_evals.append({'name': name, 'probs': probs, 'labels': labels,
                              'thr': thr, 'hp': hp,
                              'sz_sel': sz_sel, 'cov_sel': cov_sel,
                              'sz_fin': sz_fin, 'cov_fin': cov_fin})

        # Unconstrained: min sz_sel
        uncon = min(cfg_evals, key=lambda c: c['sz_sel'])
        # Constrained: min sz_sel subject to cov_sel >= cov_floor;
        # fall back to highest-coverage config if none satisfies.
        ok = [c for c in cfg_evals if c['cov_sel'] >= cov_floor]
        if ok:
            con = min(ok, key=lambda c: c['sz_sel'])
        else:
            con = max(cfg_evals, key=lambda c: c['cov_sel'])

        out_rows.append({
            'ds': disp, 'method': m,
            'unconstrained_size': uncon['sz_fin'],
            'unconstrained_cov':  uncon['cov_fin'],
            'constrained_size':   con['sz_fin'],
            'constrained_cov':    con['cov_fin'],
            'constraint_met':     len(ok) > 0,
            'cov_floor':          cov_floor,
        })

# Summary: mean over all methods per ds
import collections
agg_uncov = collections.defaultdict(list)
agg_ccov  = collections.defaultdict(list)
agg_usz   = collections.defaultdict(list)
agg_csz   = collections.defaultdict(list)
for r in out_rows:
    agg_uncov[r['ds']].append(r['unconstrained_cov'])
    agg_ccov[r['ds']].append(r['constrained_cov'])
    agg_usz[r['ds']].append(r['unconstrained_size'])
    agg_csz[r['ds']].append(r['constrained_size'])

print(f'{"Dataset":12s}  uncon_cov  con_cov   uncon_sz  con_sz   Δcov    Δsize')
all_du, all_dc, all_ds_, all_dsz = [], [], [], []
for ds in [d[2] for d in DATASETS]:
    du = np.mean(agg_uncov[ds]); dc = np.mean(agg_ccov[ds])
    su = np.mean(agg_usz[ds]);   sc = np.mean(agg_csz[ds])
    print(f'{ds:12s}  {du:.3f}      {dc:.3f}     {su:.2f}      {sc:.2f}     '
          f'{dc-du:+.3f}  {sc-su:+.2f}')
    all_du.append(du); all_dc.append(dc); all_ds_.append(su); all_dsz.append(sc)

print(f'\nMean over 8 datasets:')
print(f'  unconstrained: cov={np.mean(all_du):.3f}, size={np.mean(all_ds_):.2f}')
print(f'  constrained  : cov={np.mean(all_dc):.3f}, size={np.mean(all_dsz):.2f}')
print(f'  delta        : cov={np.mean(all_dc)-np.mean(all_du):+.3f}, '
      f'size={np.mean(all_dsz)-np.mean(all_ds_):+.2f}')

out = os.path.join(BASE, 'results', 'conformal_cal_selected_constrained.json')
json.dump(out_rows, open(out, 'w'), indent=2, default=float)
print(f'\nSaved: {out}')
