"""
Generate uniform-random partial labels for the B2 ablation.

Protocol: for each training sample with true label y_i, each non-true class
c != y_i is independently added to the candidate set with probability q.
This is the standard "uniform flipping" PLL generation protocol of Lv et al.
(ICML 2020) and contrasts with the instance-dependent model-based generation
at tau=0.3 used for the main benchmark.

We pick q such that the expected |S| matches the model-based protocol:
  E[|S|] = 1 + q * (C - 1)
For C=5 (APTOS, DRTiD) and target E[|S|] = 1.8  ->  q = 0.2.

Output: outputs/{dataset}/{backbone}/features/partial_labels_uniform_q{q}.npy
        shape (N_train, C), dtype int64, values 0/1.

Usage:
    python data/generate_pll_uniform.py --dataset aptos2019 --backbone retfound --q 0.2
    python data/generate_pll_uniform.py --dataset drtid     --backbone retfound --q 0.2
"""
import argparse, os, sys
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

N_CLASSES = {'glaucoma_fundus': 3, 'papila': 3, 'aptos2019': 5, 'mmac': 5,
             'drtid': 5, 'acne04': 4, 'breastidc': 3, 'covidgr': 5}


def load_train_labels(dataset, backbone):
    """Reuse the same train-split labels that the instance-dependent file aligns with."""
    feat_dir = os.path.join(BASE, 'outputs', dataset, backbone, 'features')
    # Labels are stored alongside features during feature extraction
    lab_path = os.path.join(feat_dir, 'labels.npy')
    if os.path.isfile(lab_path):
        return np.load(lab_path)
    # Fallback: load model-based partial labels and infer N, C from shape
    ref = os.path.join(feat_dir, 'partial_labels_model_tau0.3.npy')
    if os.path.isfile(ref):
        pl = np.load(ref)
        # True labels: use the same true-label column — but that's not stored here.
        # Need to instead re-run feature extraction or find labels elsewhere.
        raise RuntimeError(f'Cannot find {lab_path}. Provide labels manually.')
    raise RuntimeError(f'No label file at {lab_path}')


def uniform_pll(labels, C, q, seed=42):
    rng = np.random.default_rng(seed)
    N = len(labels)
    pl = np.zeros((N, C), dtype=np.int64)
    for i, y in enumerate(labels):
        pl[i, y] = 1
        for c in range(C):
            if c == y:
                continue
            if rng.binomial(1, q):
                pl[i, c] = 1
    return pl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(N_CLASSES))
    ap.add_argument('--backbone', required=True)
    ap.add_argument('--q', type=float, default=0.2,
                    help='Probability that each non-true class is added to candidate set.')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    C = N_CLASSES[args.dataset]
    labels = load_train_labels(args.dataset, args.backbone)
    print(f'[info] {args.dataset}/{args.backbone}: N={len(labels)}, C={C}, q={args.q}')

    pl = uniform_pll(labels, C, args.q, args.seed)
    sizes = pl.sum(1)
    print(f'[stats] avg|S|={sizes.mean():.2f}, '
          f'pct |S|=1: {(sizes==1).mean()*100:.1f}%, '
          f'pct |S|>=3: {(sizes>=3).mean()*100:.1f}%')

    out_dir = os.path.join(BASE, 'outputs', args.dataset, args.backbone, 'features')
    out = os.path.join(out_dir, f'partial_labels_uniform_q{args.q}.npy')
    np.save(out, pl)
    print(f'[saved] {out}')


if __name__ == '__main__':
    main()
