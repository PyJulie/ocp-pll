"""Re-extract VALEN-UCOR effective σ using CAL-SELECTED runs (matches main text)."""
import os, sys, json, math
import torch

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

rows = []
print(f'{"Dataset":10s} {"sigma_init":>10} {"sigma_eff":>10}   weights')
for ds, bb, C, disp in DATASETS:
    k = f'valen_ucor__{ds}'
    if k not in CONFIGS:
        continue
    run_name = CONFIGS[k]['name']
    init_sigma = CONFIGS[k]['hp'].get('sigma')
    path = os.path.join(BASE, f'outputs/{ds}/{bb}/results/{run_name}/best.pth')
    if not os.path.isfile(path):
        print(f'{disp:10s} missing {path}')
        continue
    sd = torch.load(path, map_location='cpu', weights_only=False)
    raw = sd['kernel.raw_deltas']
    ker = LearnableUnimodalKernel(C, init_sigma=None)
    ker.raw_deltas.data = raw
    w = ker._weights().detach().cpu().numpy()
    eff = ker.effective_sigma()
    rows.append({'ds': ds, 'disp': disp, 'init': float(init_sigma),
                 'sigma_eff': float(eff), 'w': w.tolist()})
    print(f'{disp:10s} {init_sigma:>10.1f} {eff:>10.3f}   {[round(float(x), 4) for x in w]}')

out = os.path.join(BASE, 'results', 'cal_selected_kernels.json')
with open(out, 'w') as f:
    json.dump(rows, f, indent=2)
print(f'\nWritten: {out}')
