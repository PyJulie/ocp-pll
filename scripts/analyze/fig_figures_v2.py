"""
Regenerate Figures 2, 3, 4 with cal-selection data.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, 'scripts', 'analyze'))
from conformal_pll import build_interval, compute_threshold, NAMES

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

# Load cal-selection results
cal_results = json.load(open(os.path.join(BASE, 'results', 'conformal_cal_selected.json')))
# Structure: keys like 'pop_ucor__glaucoma_fundus' -> {name, hp, final_size, final_cov, cal_sel_size}


def get_size(method, ds):
    k = f'{method}__{ds}'
    return cal_results.get(k, {}).get('final_size')

def get_cov(method, ds):
    k = f'{method}__{ds}'
    return cal_results.get(k, {}).get('final_cov')


# ────────── Figure 4: Per-dataset best-per-class ──────────
method_classes = {
    'UCOR':     UCOR,
    'Ord':      ORD,
    'PLL base': ['pop', 'valen', 'idgp'],
    'Other':    ['rc','cc','proden','able','dirk','cad','lws','cavl','pico','cel'],
}
class_colors = {'UCOR': '#2196F3', 'Ord': '#FF9800', 'PLL base': '#9E9E9E', 'Other': '#4CAF50'}

fig, ax = plt.subplots(figsize=(13, 5))
x = np.arange(len(DATASETS))
width = 0.2
for i, (cls, methods) in enumerate(method_classes.items()):
    sizes = []
    for ds, _, _ in DATASETS:
        cands = [get_size(m, ds) for m in methods if get_size(m, ds) is not None]
        sizes.append(min(cands) if cands else np.nan)
    offset = (i - 1.5) * width
    ax.bar(x + offset, sizes, width, label=cls, color=class_colors[cls],
           edgecolor='black', linewidth=0.5)
    for j, v in enumerate(sizes):
        if not np.isnan(v):
            ax.text(j + offset, v + 0.05, f'{v:.2f}', ha='center', va='bottom', fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels([d[2] for d in DATASETS], fontsize=11)
ax.set_ylabel('Conformal interval size (smaller = tighter)', fontsize=11)
ax.set_xlabel('Dataset', fontsize=11)
ax.set_title('Best-per-class conformal interval size (cal-selected, α=0.1)', fontsize=12, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 4.2)

# Star datasets where UCOR wins
for j, (ds, _, _) in enumerate(DATASETS):
    u = [get_size(m, ds) for m in UCOR if get_size(m, ds) is not None]
    o = [get_size(m, ds) for m in ORD if get_size(m, ds) is not None]
    b = [get_size(m, ds) for m in ['pop','valen','idgp'] if get_size(m, ds) is not None]
    other = [get_size(m, ds) for m in ['rc','cc','proden','able','dirk','cad','lws','cavl','pico','cel'] if get_size(m, ds) is not None]
    if u and (not o or min(u) <= min(o)) and (not b or min(u) <= min(b)) and (not other or min(u) <= min(other)):
        ax.annotate('★', (j, 4.0), ha='center', fontsize=18, color='#2196F3', fontweight='bold')

plt.tight_layout()
out = os.path.join(BASE, 'results', 'fig_per_dataset_size.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.savefig(out.replace('.png','.pdf'), bbox_inches='tight')
print(f'Saved {out}')


# ────────── Figure 2: Delta heatmap UCOR vs {base, Ord, CAVL} ──────────
PAIRS = [
    ('POP-UCOR vs POP',        'pop_ucor',   'pop'),
    ('POP-UCOR vs POP-Ord',    'pop_ucor',   'pop_ord'),
    ('POP-UCOR vs CAVL',       'pop_ucor',   'cavl'),
    ('VALEN-UCOR vs VALEN',    'valen_ucor', 'valen'),
    ('VALEN-UCOR vs VALEN-Ord','valen_ucor', 'valen_ord'),
    ('VALEN-UCOR vs CAVL',     'valen_ucor', 'cavl'),
    ('IDGP-UCOR vs IDGP',      'idgp_ucor',  'idgp'),
    ('IDGP-UCOR vs IDGP-Ord',  'idgp_ucor',  'idgp_ord'),
    ('IDGP-UCOR vs CAVL',      'idgp_ucor',  'cavl'),
]
# Load paired_bootstrap_cal_select.json to mark significance
pb = json.load(open(os.path.join(BASE, 'results', 'paired_bootstrap_cal_select.json')))
sig_map = {}
for row in pb['per_dataset']:
    sig_map[(row['A'], row['B'], row['dataset'])] = (row['significant'], row['A_better'], row['delta'])

mat = np.full((len(PAIRS), len(DATASETS)), np.nan)
sig_mat = np.zeros((len(PAIRS), len(DATASETS)), dtype=int)  # 0 ns, 1 A better, -1 B better

for i, (label, A, B) in enumerate(PAIRS):
    for j, (ds, bb, disp) in enumerate(DATASETS):
        sa = get_size(A, ds); sb = get_size(B, ds)
        if sa is None or sb is None: continue
        # Find significance
        sig, a_bet, d = sig_map.get((A, B, disp), (False, False, sa - sb))
        mat[i, j] = d
        if sig and a_bet: sig_mat[i, j] = 1
        elif sig and not a_bet: sig_mat[i, j] = -1

fig, ax = plt.subplots(figsize=(12, 5.5))
vmax = np.nanmax(np.abs(mat))
im = ax.imshow(mat, cmap='RdYlGn_r', vmin=-vmax, vmax=vmax, aspect='auto')
ax.set_xticks(range(len(DATASETS)))
ax.set_xticklabels([d[2] for d in DATASETS], fontsize=10, rotation=15, ha='right')
ax.set_yticks(range(len(PAIRS)))
ax.set_yticklabels([p[0] for p in PAIRS], fontsize=10)

for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        s = sig_mat[i, j]
        if not np.isnan(v):
            color = 'white' if abs(v) > vmax*0.55 else 'black'
            mark = '✓' if s == 1 else ('✗' if s == -1 else '')
            txt = f'{v:+.2f}\n{mark}' if mark else f'{v:+.2f}'
            ax.text(j, i, txt, ha='center', va='center',
                    fontsize=8.5, color=color, fontweight='bold' if s != 0 else 'normal')

cbar = plt.colorbar(im, ax=ax, shrink=0.85)
cbar.set_label('Δ interval size (UCOR − comparator)\nNegative (green) = UCOR tighter; ✓ = 95 % CI excludes 0', fontsize=9)
ax.set_title('UCOR vs base / fixed-σ Ord / CAVL (cal-selected, α=0.1, paired bootstrap n=200)', fontsize=11, fontweight='bold')
plt.tight_layout()
out = os.path.join(BASE, 'results', 'fig_delta_heatmap.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.savefig(out.replace('.png','.pdf'), bbox_inches='tight')
print(f'Saved {out}')


# ────────── Figure 3: Coverage–efficiency scatter (mean across datasets) ──────────
# All 19 methods, one point each
ALL = BASELINES + ORD + UCOR
fig, ax = plt.subplots(figsize=(9, 6))
for m in ALL:
    sizes = [get_size(m, ds) for ds, _, _ in DATASETS]
    covs = [get_cov(m, ds) for ds, _, _ in DATASETS]
    sizes = [s for s in sizes if s is not None]
    covs = [c for c in covs if c is not None]
    if not sizes: continue
    ms = np.mean(sizes); mc = np.mean(covs)
    if m in UCOR:
        color, marker, ms_size = '#2196F3', '*', 200
    elif m in ORD:
        color, marker, ms_size = '#FF9800', 'D', 80
    elif m in ['pop', 'valen', 'idgp']:
        color, marker, ms_size = '#9E9E9E', 's', 70
    else:
        color, marker, ms_size = '#4CAF50', 'o', 60
    ax.scatter(mc, ms, s=ms_size, color=color, marker=marker, edgecolor='black', linewidth=0.5, alpha=0.85)
    ax.annotate(NAMES[m], (mc, ms), fontsize=7.5, xytext=(3, 3), textcoords='offset points')

ax.axvline(0.9, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
ax.text(0.905, ax.get_ylim()[1]*0.98, ' target 90%', fontsize=8, color='gray', va='top')

ax.set_xlabel('Empirical coverage (mean across 8 datasets)', fontsize=11)
ax.set_ylabel('Interval size (mean across 8 datasets)', fontsize=11)
ax.set_title('Coverage–Efficiency (cal-selected, α=0.1)', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

# Legend
from matplotlib.lines import Line2D
leg_handles = [
    Line2D([0],[0],marker='*',color='w',markerfacecolor='#2196F3',markersize=14,markeredgecolor='k',label='UCOR (ours)'),
    Line2D([0],[0],marker='D',color='w',markerfacecolor='#FF9800',markersize=9,markeredgecolor='k',label='Fixed-σ Ord'),
    Line2D([0],[0],marker='s',color='w',markerfacecolor='#9E9E9E',markersize=9,markeredgecolor='k',label='PLL base (POP/VALEN/IDGP)'),
    Line2D([0],[0],marker='o',color='w',markerfacecolor='#4CAF50',markersize=8,markeredgecolor='k',label='Other PLL baselines'),
]
ax.legend(handles=leg_handles, loc='upper left', fontsize=9)

plt.tight_layout()
out = os.path.join(BASE, 'results', 'fig_coverage_efficiency.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.savefig(out.replace('.png','.pdf'), bbox_inches='tight')
print(f'Saved {out}')
