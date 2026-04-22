"""Audit: how many runs did we actually do?"""
import glob, os
from collections import defaultdict

BASE = '/mnt/sdc/julie/projects/medical-idpll'
DATASETS = [('glaucoma_fundus','retfound'),('papila','retfound'),
            ('aptos2019','retfound'),('mmac','retfound'),('drtid','retfound'),
            ('acne04','panderm'),('breastidc','uni'),('covidgr','raddino')]
BASELINES = ['rc','cc','proden','able','pop','valen','idgp','dirk','cad','lws','cavl','pico','cel']
ORD = ['pop_ord','valen_ord','idgp_ord']
UCOR = ['pop_ucor','valen_ucor','idgp_ucor']

total = 0
per_class = defaultdict(int)
per_method = defaultdict(int)
per_ds_method = {}

for ds, bb in DATASETS:
    for m in BASELINES + ORD + UCOR:
        pat = f'{BASE}/outputs/{ds}/{bb}/results/{m}_{bb}_seed42_*/result.json'
        n = len(glob.glob(pat))
        per_method[m] += n
        per_ds_method[(ds, m)] = n
        if m in BASELINES:
            per_class['baseline'] += n
        elif m in ORD:
            per_class['ord'] += n
        elif m in UCOR:
            per_class['ucor'] += n
        total += n

print(f'Total seed=42 runs with result.json: {total}')
print(f'  Non-ordinal baselines (13 methods x 8 ds): {per_class["baseline"]}')
print(f'  Fixed-sigma Ord (3 methods x 8 ds x configs): {per_class["ord"]}')
print(f'  UCOR (3 methods x 8 ds x configs): {per_class["ucor"]}')
print()
print('Per method (non-ordinal, should be 8 each - one config):')
for m in BASELINES:
    print(f'  {m:10s}: {per_method[m]}')
print()
print('Per method (Ord, multiple configs):')
for m in ORD:
    print(f'  {m:10s}: {per_method[m]}')
print()
print('Per method (UCOR, multiple configs):')
for m in UCOR:
    print(f'  {m:10s}: {per_method[m]}')
