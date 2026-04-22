"""Quantitative metric for 'visual ordinal progression' per dataset.

For each dataset, compute:
  1. Class-conditional mean features mu_c = mean(features of class c) on training set
     (using the foundation-model backbone).
  2. Ordering consistency: fraction of ordered triples (c1 < c2 < c3) where
     ||mu_c1 - mu_c2|| < ||mu_c1 - mu_c3||.  A fully ordinally-consistent feature
     space scores 1.0; a random embedding scores ~0.5.
  3. Alternative: directional alignment — compute the 1-d projection that best
     separates classes, and correlate projected coordinate with ordinal rank.
"""
import os, sys, json
import numpy as np
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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


def ordering_consistency(mus):
    """Fraction of ordered triples (c1<c2<c3) where dist(c1,c2) < dist(c1,c3)."""
    C = len(mus)
    if C < 3:
        return float('nan')
    count_ok, count_total = 0, 0
    for c1 in range(C):
        for c2 in range(c1 + 1, C):
            for c3 in range(c2 + 1, C):
                d12 = np.linalg.norm(mus[c1] - mus[c2])
                d13 = np.linalg.norm(mus[c1] - mus[c3])
                if d12 < d13:
                    count_ok += 1
                count_total += 1
    return count_ok / count_total


def rank_alignment(features, labels, C):
    """Spearman-rank-like correlation between 1st PC projection and ordinal rank."""
    mus = np.array([features[labels == c].mean(axis=0) for c in range(C)])
    # 1st principal direction of class means:
    mus_c = mus - mus.mean(axis=0)
    U, s, Vt = np.linalg.svd(mus_c, full_matrices=False)
    direction = Vt[0]  # best-separating direction
    projections = mus @ direction
    # Correlate projection rank with label rank (Spearman)
    from scipy.stats import spearmanr
    rho, _ = spearmanr(np.arange(C), projections)
    return float(abs(rho))  # sign is irrelevant


rows = []
for ds, bb, disp in DATASETS:
    feat_path = os.path.join(BASE, f'outputs/{ds}/{bb}/features/features.npy')
    label_path = os.path.join(BASE, f'outputs/{ds}/{bb}/features/labels.npy')
    if not (os.path.isfile(feat_path) and os.path.isfile(label_path)):
        print(f'[skip] {disp}: missing features')
        continue
    feats = np.load(feat_path)
    labs = np.load(label_path)
    C = int(labs.max() + 1)
    mus = np.array([feats[labs == c].mean(axis=0) for c in range(C)])
    oc = ordering_consistency(mus)
    ra = rank_alignment(feats, labs, C)
    rows.append({'ds': disp, 'C': C, 'ord_consistency': oc, 'rank_alignment': ra})
    print(f'{disp:10s} C={C}  ord_consistency={oc:.3f}  rank_alignment={ra:.3f}')

# Print sorted by rank_alignment (descending = strongest ordinal structure)
print('\nSorted by rank_alignment (strongest ordinal structure first):')
for r in sorted(rows, key=lambda x: -x['rank_alignment']):
    print(f'  {r["ds"]:10s} C={r["C"]}  ord_consist={r["ord_consistency"]:.3f}  '
          f'rank_align={r["rank_alignment"]:.3f}')

out = os.path.join(BASE, 'results', 'ordinal_progression_metric.json')
json.dump(rows, open(out, 'w'), indent=2, default=float)
print(f'\nSaved: {out}')
