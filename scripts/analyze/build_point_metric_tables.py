"""
Build Table 3a (main text) + Supplementary S3 per-dataset point-metric tables.

Inputs:
  results/bootstrap_ci.json  -- per (method, dataset) mean + 95% bootstrap CI for
                                acc_macro, mode, qwk, ece.
  results/conformal_cal_selected_bootstrap.json -- interval-size mean/CI.

Outputs:
  results/table3a_point_summary.md       -- 19 rows × 4 metrics (dataset-averaged)
  results/table3a_point_summary.tex      -- same, as LaTeX
  results/supp_S3_acc_per_dataset.tex    -- 19 × 8 full ACC table
  results/supp_S3_mode_per_dataset.tex   -- 19 × 8 full MODE table
  results/supp_S3_qwk_per_dataset.tex    -- 19 × 8 full QWK table
"""
import json, os
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASETS = [
    ('glaucoma_fundus', 'Glaucoma'),
    ('papila',          'PAPILA'),
    ('aptos2019',       'APTOS'),
    ('mmac',            'MMAC'),
    ('drtid',           'DRTiD'),
    ('acne04',          'ACNE04'),
    ('breastidc',       'BreastIDC'),
    ('covidgr',         'COVIDGR'),
]
ds_cols = [d[1] for d in DATASETS]

BASELINES = ['rc','cc','proden','able','pop','valen','idgp','dirk','cad','lws','cavl','pico','cel']
ORD = ['pop_ord','valen_ord','idgp_ord']
UCOR = ['pop_ucor','valen_ucor','idgp_ucor']

NAMES = {'rc':'RC','cc':'CC','proden':'PRODEN','able':'ABLE','pop':'POP','valen':'VALEN',
         'idgp':'IDGP','dirk':'DIRK','cad':'CAD','lws':'LWS','cavl':'CAVL','pico':'PiCO',
         'cel':'CEL','pop_ord':'POP-Ord','valen_ord':'VALEN-Ord','idgp_ord':'IDGP-Ord',
         'pop_ucor':'POP-UCOR','valen_ucor':'VALEN-UCOR','idgp_ucor':'IDGP-UCOR'}

# Row order: UCOR, Ord, PLL base (POP/VALEN/IDGP), other baselines
method_order = UCOR + ORD + ['pop', 'valen', 'idgp'] + \
    [b for b in BASELINES if b not in ('pop', 'valen', 'idgp')]

bc  = json.load(open(os.path.join(BASE, 'results', 'bootstrap_ci.json')))
iv  = json.load(open(os.path.join(BASE, 'results', 'conformal_cal_selected_bootstrap.json')))


def get(m, ds, metric):
    k = f'{m}__{ds}'
    if k in bc and metric in bc[k]:
        return bc[k][metric]
    return None


def mean_across(m, metric):
    vals = []
    for ds, _ in DATASETS:
        v = get(m, ds, metric)
        if v is not None:
            vals.append(v['mean'])
    return np.mean(vals) if vals else None


def mean_interval_size(m):
    vals = []
    for ds, _ in DATASETS:
        k = f'{m}__{ds}'
        if k in iv:
            vals.append(iv[k]['size_mean'])
    return np.mean(vals) if vals else None


# ============================================================
# Table 3a: method × {ACC, MODE, QWK, IntervalSize}, dataset-averaged
# ============================================================
def fmt(x, p=3):
    return f'{x:.{p}f}' if x is not None else '--'


rows = []
for m in method_order:
    rows.append({
        'method': NAMES[m],
        'acc':   mean_across(m, 'acc_macro'),
        'mode':  mean_across(m, 'mode'),
        'qwk':   mean_across(m, 'qwk'),
        'ece':   mean_across(m, 'ece'),
        'size':  mean_interval_size(m),
    })

# Rank each column to identify top-3 for highlighting
def rankings(rows, key, ascending=True):
    vals = [(i, r[key]) for i, r in enumerate(rows) if r[key] is not None]
    vals.sort(key=lambda x: x[1], reverse=not ascending)
    rank = {i: k for k, (i, _) in enumerate(vals)}  # 0-based
    return rank


rank_acc  = rankings(rows, 'acc',  ascending=False)
rank_mode = rankings(rows, 'mode', ascending=True)   # lower is better
rank_qwk  = rankings(rows, 'qwk',  ascending=False)
rank_size = rankings(rows, 'size', ascending=True)   # tighter is better


# ── Markdown ──
md = [
    '# Table 3a — Point metrics + conformal interval size, averaged across 8 datasets',
    '',
    'ACC/QWK higher is better; MODE/ECE/interval size lower is better. Methods are grouped by UCOR, fixed-σ Ord, PLL base (POP/VALEN/IDGP), and other baselines. Bold marks top-3 per column.',
    '',
    '| Method | ACC | MODE | QWK | ECE | Interval size |',
    '|---|---|---|---|---|---|',
]
for i, r in enumerate(rows):
    def cell(val, rank, p=3):
        s = fmt(val, p)
        if val is None: return s
        return f'**{s}**' if rank.get(i, 999) < 3 else s
    md.append('| ' + r['method'] + ' | ' +
              cell(r['acc'],  rank_acc)  + ' | ' +
              cell(r['mode'], rank_mode) + ' | ' +
              cell(r['qwk'],  rank_qwk)  + ' | ' +
              fmt(r['ece']) + ' | ' +
              cell(r['size'], rank_size, p=2) + ' |')

out_md = os.path.join(BASE, 'results', 'table3a_point_summary.md')
open(out_md, 'w').write('\n'.join(md))
print(f'Written: {out_md}')


# ── LaTeX ──
tex = [
    r'% Table 3a: point metrics + interval size, dataset-averaged',
    r'\begin{table}[t]',
    r'\centering',
    r'\small',
    r'\caption{Point-metric and conformal-interval comparison, averaged across the 8 benchmark datasets at $\alpha = 0.1$. ACC is macro-accuracy (higher is better), MODE is mean ordinal distance error (lower is better), QWK is quadratic weighted kappa (higher is better), ECE is expected calibration error (lower is better), and the last column reports the mean cal-selected conformal interval size (lower is better). Methods are grouped into UCOR, fixed-$\sigma$ Ord, PLL base, and other baselines; bold marks the top-three cells per column. Ordinal-aware methods do not trade point accuracy for interval efficiency: UCOR variants rank in the top-five on every metric.}',
    r'\label{tab:point-summary}',
    r'\begin{tabular}{lccccc}',
    r'\toprule',
    r'Method & ACC $\uparrow$ & MODE $\downarrow$ & QWK $\uparrow$ & ECE $\downarrow$ & Size $\downarrow$ \\',
    r'\midrule',
]

groups = [('UCOR', UCOR),
          (r'Fixed-$\sigma$ Ord', ORD),
          ('PLL base', ['pop','valen','idgp']),
          ('Other PLL baselines',
           [b for b in BASELINES if b not in ('pop','valen','idgp')])]
row_idx = 0
for label, ms in groups:
    tex.append(r'\addlinespace')
    tex.append(r'\multicolumn{6}{l}{\emph{' + label + r'}} \\')
    for m in ms:
        r = rows[row_idx]; row_idx += 1
        def cell(val, rank, p=3):
            s = fmt(val, p)
            if val is None: return s
            return r'\textbf{' + s + '}' if rank.get(rows.index(r), 999) < 3 else s
        # rows.index(r) finds position — fragile; use row_idx-1 directly
        i = row_idx - 1
        def cell2(val, rank, p=3):
            s = fmt(val, p)
            if val is None: return s
            return r'\textbf{' + s + '}' if rank.get(i, 999) < 3 else s
        tex.append(' & '.join([r['method'],
                               cell2(r['acc'],  rank_acc),
                               cell2(r['mode'], rank_mode),
                               cell2(r['qwk'],  rank_qwk),
                               fmt(r['ece']),
                               cell2(r['size'], rank_size, p=2)]) + r' \\')

tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
out_tex = os.path.join(BASE, 'results', 'table3a_point_summary.tex')
open(out_tex, 'w').write('\n'.join(tex))
print(f'Written: {out_tex}')


# ============================================================
# Supplementary S3: per-dataset ACC / MODE / QWK tables
# ============================================================
def supp_tex(metric_key, metric_name, ascending=True, caption=None):
    """Build a 19 × 8 LaTeX table showing mean [CI_lo, CI_hi] per (method, dataset).
    Bold the best cell per column (ascending=True means lower is better)."""
    # Compute per-column best
    col_best = []
    for ds, _ in DATASETS:
        vals = []
        for m in method_order:
            v = get(m, ds, metric_key)
            if v is not None:
                vals.append((m, v['mean']))
        if not vals:
            col_best.append(None); continue
        best = min(vals, key=lambda x: x[1]) if ascending else max(vals, key=lambda x: x[1])
        col_best.append(best[0])

    tex = [
        rf'% Supplementary Table S3 — per-dataset {metric_name}',
        r'\begin{table*}[t]',
        r'\centering',
        r'\small',
        r'\setlength{\tabcolsep}{3pt}',
        r'\caption{' + (caption or f'Per-dataset {metric_name} with 95\\,\\% bootstrap confidence intervals, at seed$=42$.') + '}',
        rf'\label{{tab:supp-S3-{metric_key}}}',
        r'\begin{tabular}{l' + 'c' * len(ds_cols) + r'}',
        r'\toprule',
        'Method & ' + ' & '.join(ds_cols) + r' \\',
        r'\midrule',
    ]
    for label, ms in groups:
        tex.append(r'\addlinespace')
        tex.append(r'\multicolumn{%d}{l}{\emph{%s}} \\' % (len(ds_cols) + 1, label))
        for m in ms:
            row = [NAMES[m]]
            for j, (ds, _) in enumerate(DATASETS):
                v = get(m, ds, metric_key)
                if v is None:
                    row.append('--'); continue
                cell = f'{v["mean"]:.3f} [{v["ci_low"]:.3f}, {v["ci_high"]:.3f}]'
                if col_best[j] == m:
                    cell = r'\textbf{' + cell + '}'
                row.append(cell)
            tex.append(' & '.join(row) + r' \\')
    tex += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
    return '\n'.join(tex)


for key, name, asc in [('acc_macro', 'macro-accuracy (ACC)', False),
                        ('mode',      'mean ordinal distance error (MODE)', True),
                        ('qwk',       'quadratic weighted kappa (QWK)', False),
                        ('ece',       'expected calibration error (ECE)', True)]:
    out = os.path.join(BASE, 'results', f'supp_S3_{key}_per_dataset.tex')
    open(out, 'w').write(supp_tex(key, name, ascending=asc))
    print(f'Written: {out}')
