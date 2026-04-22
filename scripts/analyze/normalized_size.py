"""Add normalized-size metric (size / C) for fair comparison across C."""
import json, os
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C_MAP = {'Glaucoma':3,'PAPILA':3,'APTOS':5,'MMAC':5,'DRTiD':5,
         'ACNE04':4,'BreastIDC':3,'COVIDGR':5}
data = json.load(open(os.path.join(BASE, 'results', 'conformal_cal_selected.json')))
# Compute per-method mean normalized size
from collections import defaultdict
per_method_sz = defaultdict(list)
per_method_nsz = defaultdict(list)
for k, v in data.items():
    m, ds_key = k.split('__')
    ds_map = {'glaucoma_fundus':'Glaucoma','papila':'PAPILA','aptos2019':'APTOS',
              'mmac':'MMAC','drtid':'DRTiD','acne04':'ACNE04','breastidc':'BreastIDC',
              'covidgr':'COVIDGR'}
    ds = ds_map.get(ds_key)
    if ds is None: continue
    C = C_MAP[ds]
    sz = v['final_size']
    per_method_sz[m].append(sz)
    per_method_nsz[m].append(sz / C)

import numpy as np
print(f'{"Method":12s}  mean size  mean size/C  rank_size  rank_size/C')
entries = []
for m, szs in per_method_sz.items():
    entries.append((m, np.mean(szs), np.mean(per_method_nsz[m])))
# Sort by size
entries_sz = sorted(entries, key=lambda x: x[1])
entries_nsz = sorted(entries, key=lambda x: x[2])
rank_sz = {m: i+1 for i, (m, _, _) in enumerate(entries_sz)}
rank_nsz = {m: i+1 for i, (m, _, _) in enumerate(entries_nsz)}
for m, sz, nsz in sorted(entries, key=lambda x: x[2]):
    print(f'{m:12s}  {sz:.2f}       {nsz:.3f}        {rank_sz[m]:2d}          {rank_nsz[m]:2d}')
