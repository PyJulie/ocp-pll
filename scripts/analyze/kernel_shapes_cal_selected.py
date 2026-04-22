"""
Regenerate Figure 5 using CAL-SELECTED VALEN-UCOR runs (consistent with Tables 3/4).
"""
import os, sys, json, math
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)
from methods.learned_unimodal_kernel import LearnableUnimodalKernel

CONFIGS = json.load(open(os.path.join(BASE, 'results', 'conformal_cal_selected.json')))
DATASETS = [
    ('glaucoma_fundus', 'retfound', 3, 'Glaucoma'),
    ('papila',          'retfound', 3, 'PAPILA'),
    ('aptos2019',       'retfound', 5, 'APTOS'),
    ('mmac',            'retfound', 5, 'MMAC'),
    ('drtid',           'retfound', 5, 'DRTiD'),
    ('acne04',          'panderm',  4, 'ACNE04'),
    ('breastidc',       'uni',      3, 'BreastIDC'),
    ('covidgr',         'raddino',  5, 'COVIDGR'),
]


def extract(ds, bb, C):
    k = f'valen_ucor__{ds}'
    cfg = CONFIGS[k]
    run_name = cfg['name']
    init_sigma = float(cfg['hp'].get('sigma', 1.0))
    path = os.path.join(BASE, f'outputs/{ds}/{bb}/results/{run_name}/best.pth')
    sd = torch.load(path, map_location='cpu', weights_only=False)
    raw = sd['kernel.raw_deltas']
    ker = LearnableUnimodalKernel(C, init_sigma=None)
    ker.raw_deltas.data = raw
    w = ker._weights().detach().cpu().numpy()
    return w, float(ker.effective_sigma()), init_sigma


def gaussian(n, s):
    r = np.arange(n)
    return np.exp(-(r ** 2) / (2 * s ** 2))


# ── Extract ──
results = []
for ds, bb, C, disp in DATASETS:
    w, eff, init = extract(ds, bb, C)
    results.append((disp, C, w, eff, init))
    print(f'{disp:<10} init={init:.1f}  σ_eff={eff:.3f}  '
          f'w={[round(float(x), 4) for x in w]}')


# ── Plot ──
fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
for ax, (disp, C, w, eff, init) in zip(axes.flat, results):
    r_grid = np.arange(C)
    # Gaussian init reference
    ax.plot(r_grid, gaussian(C, init), '--', color='#999999', linewidth=1.5,
            label=f'init Gaussian σ={init:.1f}')
    # Learned kernel
    stuck = abs(eff - init) < 0.02
    color = '#9E9E9E' if stuck else '#1565C0'
    ax.plot(r_grid, w, marker='o', markersize=8, linewidth=2.2,
            color=color, label=f'learned (σ$_{{eff}}$={eff:.2f})')
    ax.set_title(f'{disp}', fontsize=11, fontweight='bold')
    ax.set_xlabel(r'Ordinal distance $r$', fontsize=9)
    ax.set_xticks(r_grid)
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='upper right')
    if stuck:
        ax.text(0.5, 0.02, 'no kernel adaptation',
                transform=ax.transAxes, ha='center', va='bottom',
                fontsize=8.5, color='#C62828', style='italic')

for i, ax in enumerate(axes.flat):
    if i % 4 == 0:
        ax.set_ylabel(r'Kernel weight $w_r$', fontsize=10)

plt.tight_layout()
out = os.path.join(BASE, 'results', 'fig5_kernel_shapes')
plt.savefig(out + '.pdf', bbox_inches='tight')
plt.savefig(out + '.png', dpi=150, bbox_inches='tight')
print(f'Saved: {out}.{{pdf,png}}')


# ── Write updated eff-sigma table ──
tex = [
    r'\begin{table}[t]',
    r'\centering',
    r'\caption{Effective $\sigma$ recovered from the UCOR kernel weights learned by VALEN-UCOR on each dataset, using the cal-selected runs consistent with Table~\ref{tab:main-rank}. Values coinciding with the initialisation (Glaucoma and DRTiD) indicate that the kernel optimisation did not sharpen from the Gaussian initialisation; UCOR then degenerates to fixed-$\sigma$ Ord on those datasets.}',
    r'\label{tab:eff-sigma}',
    r'\small',
    r'\begin{tabular}{lccc}',
    r'\toprule',
    r'Dataset & Init $\sigma$ & Effective $\sigma$ & Kernel adapted? \\',
    r'\midrule',
]
for disp, C, w, eff, init in results:
    adapted = '--' if abs(eff - init) < 0.02 else r'$\checkmark$'
    tex.append(f'{disp} & {init:.1f} & {eff:.3f} & {adapted} \\\\')
tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
out_tex = os.path.join(BASE, 'results', 'table5_eff_sigma_calselected.tex')
open(out_tex, 'w').write('\n'.join(tex))
print(f'Saved: {out_tex}')
