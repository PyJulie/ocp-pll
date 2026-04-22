"""
Paired bootstrap with cal-selection for hp selection.

For each (method A, method B, dataset):
  - Both methods independently pick their best config via cal_select size
  - Use same bootstrap resample indices to compute Δ(size_A − size_B)
  - Report 95% CI and significance

Scheme per bootstrap:
  1. Resample test indices with replacement
  2. Split: cal_thr 33%, cal_sel 33%, final_test 33%
  3. For each config of A, compute cal_sel size → pick best
  4. Same for B
  5. Evaluate both on final_test → Δsize
"""
import json, glob, os, sys
import numpy as np
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, 'scripts', 'analyze'))
from conformal_pll import score_ordinal, build_interval, compute_threshold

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

ORD_OF = {'pop_ucor':'pop_ord', 'valen_ucor':'valen_ord', 'idgp_ucor':'idgp_ord'}
BASE_OF = {'pop_ucor':'pop', 'valen_ucor':'valen', 'idgp_ucor':'idgp'}
UCOR = ['pop_ucor','valen_ucor','idgp_ucor']
BASELINES = ['rc','cc','proden','able','pop','valen','idgp','dirk','cad','lws','cavl','pico','cel']
NAMES = {'pop':'POP','valen':'VALEN','idgp':'IDGP',
         'pop_ord':'POP-Ord','valen_ord':'VALEN-Ord','idgp_ord':'IDGP-Ord',
         'pop_ucor':'POP-UCOR','valen_ucor':'VALEN-UCOR','idgp_ucor':'IDGP-UCOR',
         'cavl':'CAVL'}


def load_configs(ds, bb, method):
    pat = os.path.join(BASE, f'outputs/{ds}/{bb}/results/{method}_{bb}_seed42_*/result.json')
    out = []
    for f in glob.glob(pat):
        d = os.path.dirname(f)
        if not os.path.isfile(os.path.join(d, 'probs.npy')): continue
        try: r = json.load(open(f))
        except: continue
        probs = np.load(os.path.join(d, 'probs.npy'))
        labels = np.array(r['test_metrics']['labels'])
        out.append((probs, labels))
    return out


def select_and_eval(configs, boot_idx, alpha=0.1):
    """Given configs and bootstrap indices, select best cfg by cal_sel size, eval on final_test."""
    N = len(boot_idx)
    n1 = N // 3; n2 = 2 * N // 3
    # Partition boot_idx into three parts deterministically
    cal_thr = boot_idx[:n1]; cal_sel = boot_idx[n1:n2]; test_final = boot_idx[n2:]

    best_sel = float('inf'); best_thr = None; best_probs = None; best_labels = None
    for probs, labels in configs:
        thr = compute_threshold(probs[cal_thr], labels[cal_thr], alpha, 'ordinal')
        iv = build_interval(probs[cal_sel], thr, 'ordinal')
        sz = (iv[:,1] - iv[:,0] + 1).mean()
        if sz < best_sel:
            best_sel = sz; best_thr = thr; best_probs = probs; best_labels = labels

    iv = build_interval(best_probs[test_final], best_thr, 'ordinal')
    lo, hi = iv[:,0], iv[:,1]
    y = best_labels[test_final]
    cov = ((y >= lo) & (y <= hi)).mean()
    size = (hi - lo + 1).mean()
    return float(size), float(cov)


def paired_boot(configs_A, configs_B, alpha=0.1, n_boot=200, seed=0):
    """Both methods select from their own configs per bootstrap. Δsize."""
    rng = np.random.default_rng(seed)
    # configs_A[0][1] is labels (same across all configs of same dataset)
    N = len(configs_A[0][1])
    d_sizes = []; sizes_A = []; sizes_B = []; covs_A = []; covs_B = []
    for _ in range(n_boot):
        boot_idx = rng.integers(0, N, N)
        sA, cA = select_and_eval(configs_A, boot_idx, alpha)
        sB, cB = select_and_eval(configs_B, boot_idx, alpha)
        sizes_A.append(sA); sizes_B.append(sB); covs_A.append(cA); covs_B.append(cB)
        d_sizes.append(sA - sB)
    d = np.array(d_sizes)
    return {
        'size_A': float(np.mean(sizes_A)), 'size_B': float(np.mean(sizes_B)),
        'cov_A': float(np.mean(covs_A)), 'cov_B': float(np.mean(covs_B)),
        'delta': float(d.mean()), 'lo': float(np.percentile(d, 2.5)), 'hi': float(np.percentile(d, 97.5)),
    }


print('Cal-selection paired bootstrap, n=200\n')
rows = []
for ds, bb, disp in DATASETS:
    # Preload
    cache = {}
    for m in UCOR + list(set(ORD_OF.values())) + list(set(BASE_OF.values())) + ['cavl']:
        cfgs = load_configs(ds, bb, m)
        if cfgs: cache[m] = cfgs

    for um in UCOR:
        if um not in cache: continue
        for tgt in [BASE_OF[um], ORD_OF[um], 'cavl']:
            if tgt not in cache: continue
            r = paired_boot(cache[um], cache[tgt], n_boot=200, seed=0)
            d, lo, hi = r['delta'], r['lo'], r['hi']
            sig = (lo > 0) or (hi < 0)
            # Lower size better → negative Δ = UCOR tighter (win)
            better = d < 0
            rows.append((disp, um, tgt, r['size_A'], r['size_B'], d, lo, hi, sig, better))
            mark = '✅' if (sig and better) else ('❌' if sig else '—')
            print(f'{disp:<10} {NAMES[um]:<12} vs {NAMES[tgt]:<10}  size: {r["size_A"]:.2f}/{r["size_B"]:.2f}  Δ={d:+.3f} [{lo:+.3f}, {hi:+.3f}]  {mark}')

# Tally
tally = {}
for disp, um, tgt, sa, sb, d, lo, hi, sig, better in rows:
    key = (NAMES[um], NAMES[tgt])
    tally.setdefault(key, [0, 0, 0])
    if sig and better: tally[key][0] += 1
    elif sig and not better: tally[key][1] += 1
    else: tally[key][2] += 1

print('\n=== Tally ===')
print(f'{"UCOR":<12} {"vs Target":<12} {"✅ wins":>8} {"❌ loss":>8} {"— NS":>7}')
for (um, tgt), (w, l, t) in tally.items():
    print(f'{um:<12} {tgt:<12} {w:>8} {l:>8} {t:>7}')

# Save
out = {'alpha': 0.1, 'n_boot': 200, 'method': 'cal-select'}
out['tally'] = {f'{um}_vs_{tgt}': {'wins': w, 'losses': l, 'ns': t} for (um, tgt), (w,l,t) in tally.items()}
out['per_dataset'] = [{'dataset': disp, 'A': um, 'B': tgt, 'size_A': sa, 'size_B': sb,
                       'delta': d, 'ci_lo': lo, 'ci_hi': hi, 'significant': sig, 'A_better': better}
                      for disp, um, tgt, sa, sb, d, lo, hi, sig, better in rows]
open(os.path.join(BASE, 'results', 'paired_bootstrap_cal_select.json'), 'w').write(json.dumps(out, indent=2, default=float))
print('\nWritten: results/paired_bootstrap_cal_select.json')
