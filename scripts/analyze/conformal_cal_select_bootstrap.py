"""
Supplementary S2: cal-selected conformal interval size & coverage
with 1000-resample bootstrap 95% CI per (method, dataset) cell.

For each (method, dataset):
  - Reuse 3-way split seed=0 to pick the cal-selected config (same as main table).
  - On the final_test fold, resample indices with replacement 1000 times.
  - Report mean size and coverage with 95% CI.

Outputs:
  results/conformal_cal_selected_bootstrap.json
  results/supp_S2_size_table.md
  results/supp_S2_size_table.tex
  results/supp_S2_coverage_table.md
"""
import json, os, sys
import numpy as np
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, 'scripts', 'analyze'))
from conformal_pll import build_interval, compute_threshold, NAMES
from conformal_cal_select import load_configs, DATASETS, ALL, BASELINES, ORD, UCOR

B = 1000       # bootstrap resamples
ALPHA = 0.1
SEED = 0


def cal_selected_test_eval(configs, alpha, seed):
    """Pick cal-selected config; return (probs_test, labels_test, iv_test, hp)."""
    if not configs:
        return None
    N = len(configs[0][2])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)
    n1 = N // 3
    n2 = 2 * N // 3
    cal_thr_idx, cal_sel_idx, test_idx = idx[:n1], idx[n1:n2], idx[n2:]

    best_sel, best_cfg = np.inf, None
    for (name, probs, labels, hp) in configs:
        thr = compute_threshold(probs[cal_thr_idx], labels[cal_thr_idx], alpha, 'ordinal')
        iv = build_interval(probs[cal_sel_idx], thr, 'ordinal')
        sz = float((iv[:, 1] - iv[:, 0] + 1).mean())
        if sz < best_sel:
            best_sel, best_cfg = sz, (name, probs, labels, hp, thr)

    name, probs, labels, hp, thr = best_cfg
    iv_test = build_interval(probs[test_idx], thr, 'ordinal')
    y_test = labels[test_idx]
    return {
        'name': name, 'hp': hp,
        'iv_test': iv_test, 'y_test': y_test,
        'cal_sel_size': best_sel,
    }


def bootstrap_ci(iv, y, B=1000, seed=1):
    sizes = iv[:, 1] - iv[:, 0] + 1
    covered = (y >= iv[:, 0]) & (y <= iv[:, 1])
    N = len(y)
    rng = np.random.default_rng(seed)
    size_boot = np.empty(B)
    cov_boot = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, N, N)
        size_boot[b] = sizes[idx].mean()
        cov_boot[b] = covered[idx].mean()
    return {
        'size_mean': float(sizes.mean()),
        'size_ci_lo': float(np.quantile(size_boot, 0.025)),
        'size_ci_hi': float(np.quantile(size_boot, 0.975)),
        'cov_mean':  float(covered.mean()),
        'cov_ci_lo':  float(np.quantile(cov_boot, 0.025)),
        'cov_ci_hi':  float(np.quantile(cov_boot, 0.975)),
        'n_test':     int(N),
    }


# ─── Main loop ───
records = {}
for ds, bb, disp in DATASETS:
    print(f'\n=== {disp} ===')
    for m in ALL:
        cfgs = load_configs(ds, bb, m)
        if not cfgs:
            continue
        r = cal_selected_test_eval(cfgs, ALPHA, SEED)
        if r is None:
            continue
        ci = bootstrap_ci(r['iv_test'], r['y_test'], B=B, seed=1)
        rec = {'name': r['name'], 'hp': r['hp'], **ci}
        records[f'{m}__{ds}'] = rec
        print(f'  {NAMES[m]:<14} size={ci["size_mean"]:.2f} '
              f'[{ci["size_ci_lo"]:.2f},{ci["size_ci_hi"]:.2f}]  '
              f'cov={ci["cov_mean"]:.3f}')

out_json = os.path.join(BASE, 'results', 'conformal_cal_selected_bootstrap.json')
json.dump(records, open(out_json, 'w'), indent=2, default=float)
print(f'\nWritten: {out_json}')


# ─── Build tables ───
def fmt(ci, precision=2):
    return f'{ci["size_mean"]:.{precision}f} [{ci["size_ci_lo"]:.{precision}f},{ci["size_ci_hi"]:.{precision}f}]'


def fmt_cov(ci):
    return f'{ci["cov_mean"]:.3f} [{ci["cov_ci_lo"]:.3f},{ci["cov_ci_hi"]:.3f}]'


# Row order: UCOR, Ord, PLL-base (POP/VALEN/IDGP), other baselines — sorted by mean size
method_order = UCOR + ORD + ['pop', 'valen', 'idgp'] + \
    [b for b in BASELINES if b not in ('pop', 'valen', 'idgp')]
disp_cols = [d[2] for d in DATASETS]


def mean_size_of(m):
    vals = [records[f'{m}__{d[0]}']['size_mean']
            for d in DATASETS if f'{m}__{d[0]}' in records]
    return np.mean(vals) if vals else np.inf


# ─── Markdown table ───
md = ['# Supplementary Table S2 — Cal-selected interval size with 95% bootstrap CI',
      '',
      f'Evaluation protocol: 3-way split (33% cal-threshold / 33% cal-selection / '
      f'34% final-test), seed=0, $\\alpha={ALPHA}$, 1000 bootstrap resamples of the '
      f'final-test fold. Cells show mean size $[lo, hi]$.',
      '']
hdr = ['Method'] + disp_cols + ['Mean']
md.append('| ' + ' | '.join(hdr) + ' |')
md.append('|' + '|'.join(['---'] * len(hdr)) + '|')
for m in method_order:
    row = [NAMES.get(m, m)]
    for ds, _, _ in DATASETS:
        k = f'{m}__{ds}'
        row.append(fmt(records[k]) if k in records else '—')
    row.append(f'{mean_size_of(m):.2f}')
    md.append('| ' + ' | '.join(row) + ' |')

out_md = os.path.join(BASE, 'results', 'supp_S2_size_table.md')
open(out_md, 'w').write('\n'.join(md))
print(f'Written: {out_md}')


# ─── Coverage table (markdown) ───
md_c = ['# Supplementary Table S2b — Empirical coverage with 95% bootstrap CI',
        '',
        f'Target coverage: $1 - \\alpha = {1-ALPHA:.2f}$. Cells show '
        f'coverage $[lo, hi]$.',
        '']
md_c.append('| ' + ' | '.join(hdr) + ' |')
md_c.append('|' + '|'.join(['---'] * len(hdr)) + '|')
for m in method_order:
    row = [NAMES.get(m, m)]
    cs = []
    for ds, _, _ in DATASETS:
        k = f'{m}__{ds}'
        if k in records:
            row.append(fmt_cov(records[k]))
            cs.append(records[k]['cov_mean'])
        else:
            row.append('—')
    row.append(f'{np.mean(cs):.3f}' if cs else '—')
    md_c.append('| ' + ' | '.join(row) + ' |')
out_md_c = os.path.join(BASE, 'results', 'supp_S2_coverage_table.md')
open(out_md_c, 'w').write('\n'.join(md_c))
print(f'Written: {out_md_c}')


# ─── LaTeX size table (elsarticle, booktabs) ───
tex = [r'% Supplementary Table S2 — Interval size with 95 % bootstrap CI',
       r'\begin{table*}[t]',
       r'\centering',
       r'\small',
       r'\setlength{\tabcolsep}{3pt}',
       r'\caption{Cal-selected conformal interval size with 95\,\% bootstrap confidence '
       r'intervals, per method per dataset, at $\alpha=0.1$. Cells report '
       r'$\text{mean}\,[\text{CI}_{\text{lo}}, \text{CI}_{\text{hi}}]$. '
       r'Methods are grouped into UCOR, fixed-$\sigma$ Ord, PLL base, and other '
       r'baselines; within each group rows are kept in the order introduced in the main text. '
       r'Tighter intervals are better; the target coverage $0.9$ is approximately matched '
       r'by all methods (Table~S2b).}',
       r'\label{tab:supp-S2-size}']
tex.append(r'\begin{tabular}{l' + 'c' * (len(disp_cols) + 1) + r'}')
tex.append(r'\toprule')
tex.append(r'Method & ' + ' & '.join(disp_cols) + r' & Mean \\')
tex.append(r'\midrule')

group_order = [('UCOR', UCOR),
               ('Fixed-$\\sigma$ Ord', ORD),
               ('PLL base', ['pop', 'valen', 'idgp']),
               ('Other PLL baselines',
                [b for b in BASELINES if b not in ('pop', 'valen', 'idgp')])]
for label, ms in group_order:
    tex.append(r'\addlinespace')
    tex.append(r'\multicolumn{%d}{l}{\emph{%s}} \\' % (len(disp_cols) + 2, label))
    for m in ms:
        row = [NAMES.get(m, m)]
        for ds, _, _ in DATASETS:
            k = f'{m}__{ds}'
            row.append(fmt(records[k]) if k in records else '--')
        row.append(f'{mean_size_of(m):.2f}')
        tex.append(' & '.join(row) + r' \\')

tex += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
out_tex = os.path.join(BASE, 'results', 'supp_S2_size_table.tex')
open(out_tex, 'w').write('\n'.join(tex))
print(f'Written: {out_tex}')
