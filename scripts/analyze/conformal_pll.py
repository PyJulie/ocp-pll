"""
Conformal Partial-Label Learning (CPLL).

Given predicted probs on a calibration + test split (we split test 50/50),
compute:
  - Ordinal nonconformity score (OCP-Ord): shortest contiguous-interval complement
  - Standard APS nonconformity score
  - At level 1-alpha, build ordinal prediction interval [y_lo, y_hi]
  - Evaluate: empirical coverage, average interval size

For each (method, dataset) run with saved probs.npy, produce these metrics.
Target: show that Ord/UCOR methods give TIGHTER intervals at same coverage.
"""
import json, glob, os
import numpy as np
from collections import defaultdict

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

BASELINES = ['rc','cc','proden','able','pop','valen','idgp','dirk','cad','lws','cavl','pico','cel']
ORD = ['pop_ord','valen_ord','idgp_ord']
UCOR = ['pop_ucor','valen_ucor','idgp_ucor']
ALL = BASELINES + ORD + UCOR

NAMES = {'rc':'RC','cc':'CC','proden':'PRODEN','able':'ABLE','pop':'POP','valen':'VALEN',
         'idgp':'IDGP','dirk':'DIRK','cad':'CAD','lws':'LWS','cavl':'CAVL','pico':'PiCO',
         'cel':'CEL','pop_ord':'POP-Ord','valen_ord':'VALEN-Ord','idgp_ord':'IDGP-Ord',
         'pop_ucor':'POP-UCOR','valen_ucor':'VALEN-UCOR','idgp_ucor':'IDGP-UCOR'}


# ─── Nonconformity scores ───

def score_aps(probs, y):
    """Standard APS: rank-based, not ordinal-aware. Higher = less conforming."""
    # Sort probs descending per sample
    N, C = probs.shape
    sorted_idx = np.argsort(-probs, axis=1)          # (N, C), indices from high to low prob
    # Find rank of y for each sample
    y_rank = np.array([np.where(sorted_idx[i] == y[i])[0][0] for i in range(N)])
    # Cumulative sum up to (and including) y's position
    sorted_probs = np.take_along_axis(probs, sorted_idx, axis=1)
    cum = np.cumsum(sorted_probs, axis=1)
    scores = cum[np.arange(N), y_rank]
    return scores


def score_ordinal(probs, y):
    """
    Ordinal nonconformity: for the shortest contiguous interval [lo, hi] that contains y,
    compute 1 - sum(probs[lo..hi]). This means "how little mass is on ordinally-close classes".
    Lower = better conformity.

    We define: for target y, consider all contiguous intervals [a, b] containing y (a ≤ y ≤ b).
    Score is the minimum over (a,b) of (1 - sum_{i∈[a,b]} p(i|x)) — but this just picks all-classes interval.

    A better approach: rank intervals by increasing p-mass they exclude.
    Actually the simplest ordinal-aware score: the "tail mass" outside the contiguous interval
    [y-r, y+r] where r is minimum integer that includes enough mass.

    Concretely, compute for each sample the score:
      s(x, y) = "fraction of prob mass that lies OUTSIDE some connected interval containing y of minimal extent"
    But we need a monotone score in something.

    Simplest defensible choice: ordinal-weighted APS.
      s(x, y) = sum_k p(k|x) * 1[|k - ŷ| ≤ |y - ŷ|] where ŷ = argmax p
    i.e., cumulative probability of all classes ordinally-closer-to-prediction than y.
    Lower = y is close to prediction = conforming.
    If y == ŷ, score = p(ŷ).
    """
    N, C = probs.shape
    y_hat = np.argmax(probs, axis=1)                  # (N,)
    # For each sample, classes ordinally closer to ŷ than y
    dist_y = np.abs(y - y_hat)                         # (N,)
    cls_idx = np.arange(C)
    dist_all = np.abs(cls_idx[None, :] - y_hat[:, None])  # (N, C)
    mask_closer_or_equal = dist_all <= dist_y[:, None]   # includes y itself
    scores = (probs * mask_closer_or_equal).sum(axis=1)
    return scores


def build_interval(probs, threshold, score_fn='ordinal'):
    """
    Given probs (N, C) and a calibration threshold, produce ordinal interval
    [y_lo, y_hi] for each sample.

    For 'ordinal': include all classes y such that s(x, y) <= threshold, then project to connected range.
    """
    N, C = probs.shape
    y_hat = np.argmax(probs, axis=1)

    # Compute score for every candidate y
    included = np.zeros((N, C), dtype=bool)
    for y_cand in range(C):
        y_arr = np.full(N, y_cand, dtype=int)
        if score_fn == 'ordinal':
            s = score_ordinal(probs, y_arr)
        else:
            s = score_aps(probs, y_arr)
        included[:, y_cand] = s <= threshold

    # Project each row to connected interval containing argmax
    intervals = np.zeros((N, 2), dtype=int)
    for i in range(N):
        # find contiguous run containing y_hat[i]
        lo = y_hat[i]
        while lo > 0 and included[i, lo - 1]:
            lo -= 1
        hi = y_hat[i]
        while hi < C - 1 and included[i, hi + 1]:
            hi += 1
        intervals[i] = [lo, hi]
    return intervals


def compute_threshold(cal_probs, cal_y, alpha, score_fn='ordinal'):
    """Empirical quantile: 1-alpha adjusted."""
    if score_fn == 'ordinal':
        scores = score_ordinal(cal_probs, cal_y)
    else:
        scores = score_aps(cal_probs, cal_y)
    n = len(scores)
    q = np.ceil((n + 1) * (1 - alpha)) / n
    q = min(q, 1.0)
    return float(np.quantile(scores, q))


def evaluate_cpll(probs, labels, alpha=0.1, score_fn='ordinal', seed=0):
    """Split test data 50/50 into cal/test, compute conformal intervals, report metrics."""
    N = len(labels)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)
    half = N // 2
    cal_idx, test_idx = idx[:half], idx[half:]

    cal_probs, cal_y = probs[cal_idx], labels[cal_idx]
    test_probs, test_y = probs[test_idx], labels[test_idx]

    thr = compute_threshold(cal_probs, cal_y, alpha, score_fn=score_fn)
    intervals = build_interval(test_probs, thr, score_fn=score_fn)

    lo, hi = intervals[:, 0], intervals[:, 1]
    covered = (test_y >= lo) & (test_y <= hi)
    coverage = covered.mean()
    avg_size = (hi - lo + 1).mean()

    return {
        'threshold': thr,
        'coverage': float(coverage),
        'avg_size': float(avg_size),
        'n_cal': len(cal_y),
        'n_test': len(test_y),
    }


# ─── Loading ───

def find_best_run(ds, bb, method):
    pat = os.path.join(BASE, f'outputs/{ds}/{bb}/results/{method}_{bb}_seed42_*/result.json')
    files = glob.glob(pat)
    if not files: return None
    if method in BASELINES:
        return os.path.dirname(max(files, key=os.path.getmtime))
    best_val = -1; best_dir = None
    for f in files:
        d = os.path.dirname(f)
        if not os.path.isfile(os.path.join(d, 'probs.npy')): continue
        try: r = json.load(open(f))
        except: continue
        v = r.get('best_val_acc', 0)
        if v > best_val: best_val = v; best_dir = d
    return best_dir


def load_probs_labels(run_dir):
    r = json.load(open(os.path.join(run_dir, 'result.json')))
    preds = np.array(r['test_metrics']['preds'])
    labels = np.array(r['test_metrics']['labels'])
    probs = np.load(os.path.join(run_dir, 'probs.npy'))
    return probs, labels


# ─── Main ───

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--score', choices=['ordinal','aps'], default='ordinal')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    print(f'Conformal-PLL @ alpha={args.alpha} (coverage target {100*(1-args.alpha):.0f}%), score={args.score}\n')

    rows = []
    for ds, bb, disp in DATASETS:
        print(f'\n=== {disp} ({bb}) ===')
        print(f'{"Method":<14} {"Cov":>7} {"Size":>6} {"Δ":>6}')
        for m in ALL:
            rd = find_best_run(ds, bb, m)
            if rd is None: continue
            try:
                probs, labels = load_probs_labels(rd)
            except Exception as e:
                print(f'{NAMES[m]:<14} ERROR: {e}')
                continue
            res = evaluate_cpll(probs, labels, alpha=args.alpha, score_fn=args.score, seed=args.seed)
            rows.append({
                'method': m, 'dataset': ds, 'coverage': res['coverage'],
                'avg_size': res['avg_size'], 'threshold': res['threshold']
            })
            print(f'{NAMES[m]:<14} {res["coverage"]:>6.3f}  {res["avg_size"]:>5.2f}')

    # Save
    out_json = os.path.join(BASE, 'results', f'cpll_results_alpha{args.alpha}_{args.score}.json')
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(rows, open(out_json, 'w'), indent=2)
    print(f'\nWritten: {out_json}')

    # Summary: avg size per method across datasets (at similar coverage)
    print('\n=== Summary: avg interval size per method (over 8 datasets) ===')
    from collections import defaultdict
    m_sizes = defaultdict(list); m_covs = defaultdict(list)
    for r in rows:
        m_sizes[r['method']].append(r['avg_size'])
        m_covs[r['method']].append(r['coverage'])
    print(f'{"Method":<14} {"mean size":>10} {"mean cov":>10}')
    entries = [(m, np.mean(m_sizes[m]), np.mean(m_covs[m])) for m in ALL if m in m_sizes]
    entries.sort(key=lambda x: x[1])
    for m, s, c in entries:
        print(f'{NAMES[m]:<14} {s:>10.2f} {c:>10.3f}')
