"""
Cal-set selection for Ord/UCOR configs.

Scheme:
  - Split test into 3 parts (cal_thr 33%, cal_select 33%, test_final 33%)
  - For each config: threshold = cal_thr quantile; pick config with smallest cal_select interval
  - Report final_test interval size & coverage on held-out test_final

This avoids relying on broken best_val_acc for config selection.
"""
import json, glob, os, sys
import numpy as np
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, 'scripts', 'analyze'))
from conformal_pll import (score_ordinal, build_interval, compute_threshold, NAMES)

DATASETS = [
    ('glaucoma_fundus', 'retfound', 'Glaucoma'),
    ('papila',          'retfound', 'PAPILA'),
    ('aptos2019',       'retfound', 'APTOS'),
    ('mmac',            'retfound', 'MMAC'),
    ('drtid',           'retfound', 'DRTiD'),
    ('acne04',          'panderm',  'ACNE04'),
    ('breastidc',       'uni',      'BreastIDC'),
    ('covidgr',         'raddino',  'COVIDGR'),
]
BASELINES = ['rc','cc','proden','able','pop','valen','idgp','dirk','cad','lws','cavl','pico','cel']
ORD = ['pop_ord','valen_ord','idgp_ord']
UCOR = ['pop_ucor','valen_ucor','idgp_ucor']
ALL = BASELINES + ORD + UCOR


def load_configs(ds, bb, method):
    """Return list of (config_name, probs, labels, hp) for each run of method on ds."""
    pat = os.path.join(BASE, f'outputs/{ds}/{bb}/results/{method}_{bb}_seed42_*/result.json')
    out = []
    for f in glob.glob(pat):
        d = os.path.dirname(f)
        if not os.path.isfile(os.path.join(d, 'probs.npy')): continue
        try:
            r = json.load(open(f))
        except: continue
        probs = np.load(os.path.join(d, 'probs.npy'))
        labels = np.array(r['test_metrics']['labels'])
        hp = r.get('hyperparams') or {}
        name = f"{os.path.basename(d)}"
        out.append((name, probs, labels, hp))
    return out


def conformal_select(configs, alpha=0.1, seed=0):
    """
    Split test 3-way. Pick best config by cal_select interval size. Report on final_test.
    Baselines have only 1 config.
    """
    if not configs: return None
    N = len(configs[0][2])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)
    n1 = N // 3; n2 = 2 * N // 3
    cal_thr_idx = idx[:n1]
    cal_sel_idx = idx[n1:n2]
    test_idx = idx[n2:]

    best_sel = float('inf'); best_cfg = None

    for (name, probs, labels, hp) in configs:
        # Compute threshold on cal_thr
        thr = compute_threshold(probs[cal_thr_idx], labels[cal_thr_idx], alpha, 'ordinal')
        # Evaluate on cal_select
        iv = build_interval(probs[cal_sel_idx], thr, 'ordinal')
        sz = (iv[:,1] - iv[:,0] + 1).mean()
        if sz < best_sel:
            best_sel = sz; best_cfg = (name, probs, labels, hp, thr)

    # Final eval on test_idx
    name, probs, labels, hp, thr = best_cfg
    iv = build_interval(probs[test_idx], thr, 'ordinal')
    lo, hi = iv[:,0], iv[:,1]
    y = labels[test_idx]
    cov = ((y >= lo) & (y <= hi)).mean()
    sz = (hi - lo + 1).mean()
    return {
        'name': name, 'hp': hp, 'final_size': float(sz), 'final_cov': float(cov),
        'cal_sel_size': float(best_sel),
    }


# Run for all methods × datasets
results = {}
for ds, bb, disp in DATASETS:
    print(f'\n=== {disp} ===')
    print(f'{"Method":<14} {"final_size":>11} {"final_cov":>11} {"best hp":<40}')
    results[ds] = {}
    for m in ALL:
        cfgs = load_configs(ds, bb, m)
        if not cfgs: continue
        r = conformal_select(cfgs, alpha=0.1, seed=0)
        if r is None: continue
        results[ds][m] = r
        hp_str = ', '.join(f'{k}={v}' for k, v in r['hp'].items() if v is not None)[:38]
        print(f'{NAMES[m]:<14} {r["final_size"]:>11.2f} {r["final_cov"]:>11.3f} {hp_str}')

# Summary
print('\n\n=== Summary: cal-selected final interval size ===')
print(f'{"Method":<14} {"mean size":>10} {"mean cov":>10}')
m_sizes = defaultdict(list); m_covs = defaultdict(list)
for ds, by_m in results.items():
    for m, r in by_m.items():
        m_sizes[m].append(r['final_size'])
        m_covs[m].append(r['final_cov'])
entries = [(m, np.mean(m_sizes[m]), np.mean(m_covs[m])) for m in ALL if m in m_sizes]
entries.sort(key=lambda x: x[1])
for m, s, c in entries:
    print(f'{NAMES[m]:<14} {s:>10.2f} {c:>10.3f}')

# Save JSON
out_json = {}
for ds, by_m in results.items():
    for m, r in by_m.items():
        out_json[f'{m}__{ds}'] = r
open(os.path.join(BASE, 'results', 'conformal_cal_selected.json'), 'w').write(json.dumps(out_json, indent=2, default=float))
print('\nWritten: results/conformal_cal_selected.json')
