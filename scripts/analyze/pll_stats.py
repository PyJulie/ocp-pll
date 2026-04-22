"""Compute partial-label candidate-set statistics for all 8 datasets."""
import numpy as np, os

PAIRS = [
    ('glaucoma_fundus', 'retfound', 3, 'Glaucoma'),
    ('papila',          'retfound', 3, 'PAPILA'),
    ('aptos2019',       'retfound', 5, 'APTOS'),
    ('mmac',            'retfound', 5, 'MMAC'),
    ('drtid',           'retfound', 5, 'DRTiD'),
    ('acne04',          'panderm',  4, 'ACNE04'),
    ('breastidc',       'uni',      3, 'BreastIDC'),
    ('covidgr',         'raddino',  5, 'COVIDGR'),
]

BASE = '/mnt/sdc/julie/projects/medical-idpll'

hdr = ['dataset', 'C', 'N', 'avg|S|', '%|S|=1', '%|S|=2', '%|S|>=3', 'avg_ord_spread']
print(' '.join(f'{h:>10}' for h in hdr))
for ds, bb, C, disp in PAIRS:
    path = os.path.join(BASE, f'outputs/{ds}/{bb}/features/partial_labels_model_tau0.3.npy')
    if not os.path.isfile(path):
        print(f'{disp:>10} MISSING {path}')
        continue
    pl = np.load(path)
    sizes = pl.sum(1)
    N = len(sizes)
    avg = sizes.mean()
    pct1 = (sizes==1).mean()*100
    pct2 = (sizes==2).mean()*100
    pct3 = (sizes>=3).mean()*100
    cls = np.arange(C)
    spread = []
    for s in pl[sizes>=2]:
        idx = cls[s > 0]
        if len(idx) >= 2:
            spread.append(idx.max() - idx.min())
    spread_mean = np.mean(spread) if spread else 0
    row = [disp, str(C), str(N), f'{avg:.2f}', f'{pct1:.1f}', f'{pct2:.1f}', f'{pct3:.1f}', f'{spread_mean:.2f}']
    print(' '.join(f'{x:>10}' for x in row))
