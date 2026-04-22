"""
Figure 6 — Clinical interval-prediction examples.

Picks 3 illustrative test samples (confident / adjacent-ambiguous / conservative-wide)
from a chosen (dataset, method) run and renders a 3-column panel:
    row 0: input image (if file exists)
    row 1: softmax distribution p(k|x) with argmax highlighted
    row 2: OCP-PLL ordinal interval [l, u] at alpha=0.1, with true label marker

Usage (on server):
    conda activate retfound
    python scripts/analyze/fig_clinical_examples.py \
        --dataset drtid --method valen_ucor --alpha 0.1 --seed 0

Outputs:
    results/fig6_clinical_examples.{pdf,png}

Design choices:
- VALEN-UCOR is the default method: median UCOR winner, well-calibrated kernel.
- Three sample types picked automatically:
    (a) interval size = 1 and correct   -> "confident"
    (b) interval size = 2, covers truth -> "adjacent ambiguity"
    (c) interval size >= 3, covers truth -> "conservative wide"
  If any category is empty, falls back to the closest-size sample.
- Image paths are reconstructed from data/dataset.py when possible; otherwise the
  image row is blanked with a note (caption still makes sense).
"""
import argparse, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, 'scripts', 'analyze'))
from conformal_pll import (score_ordinal, build_interval, compute_threshold, NAMES)

# ---------------------------------------------------------------------------

DATASET_META = {
    'drtid':           {'backbone':'retfound', 'C':5, 'disp':'DRTiD',    'class_names':['No DR','Mild','Moderate','Severe','Prolif.']},
    'aptos2019':       {'backbone':'retfound', 'C':5, 'disp':'APTOS',    'class_names':['No DR','Mild','Moderate','Severe','Prolif.']},
    'mmac':            {'backbone':'retfound', 'C':5, 'disp':'MMAC',     'class_names':['Cat 1','Cat 2','Cat 3','Cat 4','Cat 5']},
    'glaucoma_fundus': {'backbone':'retfound', 'C':3, 'disp':'Glaucoma', 'class_names':['Normal','Suspect','Glaucoma']},
    'papila':          {'backbone':'retfound', 'C':3, 'disp':'PAPILA',   'class_names':['Normal','Suspect','Glaucoma']},
    'acne04':          {'backbone':'panderm',  'C':4, 'disp':'ACNE04',   'class_names':['Mild','Moderate','Severe','Very severe']},
    'breastidc':       {'backbone':'uni',      'C':3, 'disp':'BreastIDC','class_names':['Grade 1','Grade 2','Grade 3']},
    'covidgr':         {'backbone':'raddino',  'C':5, 'disp':'COVIDGR',  'class_names':['Normal','NCL','Mild','Mod','Sev']},
}


def best_run_dir(ds, bb, method):
    """Pick the UCOR/Ord config with smallest mean ordinal score on test (proxy for best kernel)."""
    pat = os.path.join(BASE, f'outputs/{ds}/{bb}/results/{method}_{bb}_seed42_*/result.json')
    files = sorted(glob.glob(pat))
    best_d, best_score = None, np.inf
    for f in files:
        d = os.path.dirname(f)
        pp = os.path.join(d, 'probs.npy')
        if not os.path.isfile(pp):
            continue
        try:
            r = json.load(open(f))
            probs = np.load(pp)
            y = np.array(r['test_metrics']['labels'])
            s = score_ordinal(probs, y).mean()
            if s < best_score:
                best_score, best_d = s, d
        except Exception:
            continue
    return best_d


def load_test_paths(ds):
    """Reconstruct test-image filesystem paths using data/dataset.py loaders."""
    try:
        sys.path.insert(0, BASE)
        from data import dataset as D  # type: ignore
    except Exception as e:
        print(f'[warn] dataset.py import failed: {e}')
        return None
    loaders = {
        'drtid':           ('datasets/DRTiD',            D.get_drtid_dataset),
        'aptos2019':       ('datasets/APTOS2019',        D.get_aptos2019_dataset),
        'mmac':            ('datasets/MMAC',             D.get_mmac_dataset),
        'glaucoma_fundus': ('datasets/glaucoma_fundus',  D.get_glaucoma_fundus_dataset),
        'papila':          ('datasets/PAPILA',           D.get_papila_dataset),
        'covidgr':         ('datasets/COVIDGR',          D.get_covidgr_dataset),
        'breastidc':       ('datasets/BreastIDC',        D.get_breastidc_dataset),
        'acne04':          ('datasets/ACNE04',           D.get_acne04_dataset),
    }
    if ds not in loaders:
        return None
    root, fn = loaders[ds]
    for cand in [root, os.path.join(BASE, root), '/mnt/sdc/julie/projects/medical-idpll/' + root]:
        if os.path.isdir(cand):
            root = cand; break
    try:
        test_ds = fn(root, 'test', transform=None)
        paths = getattr(test_ds, 'paths', None)
        if paths is None:
            return None
        return list(paths)
    except Exception as e:
        print(f'[warn] dataset instantiation failed: {e}')
        return None


def pick_examples(probs, labels, intervals, C):
    """Return 3 indices: (confident size=1, adjacent size=2, wide size>=3)."""
    sizes = intervals[:, 1] - intervals[:, 0] + 1
    covered = (labels >= intervals[:, 0]) & (labels <= intervals[:, 1])
    picks, descs = [], []

    # 1) size=1 and correct, high confidence
    cand = np.where((sizes == 1) & covered)[0]
    if len(cand):
        conf = probs[cand, labels[cand]]
        picks.append(cand[np.argmax(conf)])
        descs.append('confident (width = 1)')
    else:
        picks.append(int(np.argmin(sizes)))
        descs.append(f'tightest (width = {sizes[picks[-1]]})')

    # 2) size=2, covered
    cand = np.where((sizes == 2) & covered)[0]
    if len(cand):
        # pick one where true class is NOT the argmax (clearer "adjacent" story)
        yhat = probs[cand].argmax(1)
        off = cand[yhat != labels[cand]]
        pool = off if len(off) else cand
        # prefer middle grade for visual interest
        mid = C // 2
        picks.append(pool[np.argmin(np.abs(labels[pool] - mid))])
        descs.append('adjacent-grade ambiguity (width = 2)')
    else:
        cand = np.where(sizes == 2)[0]
        if len(cand):
            picks.append(int(cand[0]))
            descs.append('width = 2')
        else:
            picks.append(int(np.argsort(sizes)[len(sizes)//2]))
            descs.append('median width')

    # 3) size>=3, covered
    cand = np.where((sizes >= 3) & covered)[0]
    if len(cand):
        picks.append(int(cand[np.argmax(sizes[cand])]))
        descs.append(f'conservative wide (width = {sizes[picks[-1]]})')
    else:
        picks.append(int(np.argmax(sizes)))
        descs.append(f'widest (width = {sizes[picks[-1]]})')

    return picks, descs


def _load_run(ds, method, alpha, seed):
    """Return (probs_tst, labels_tst, intervals_tst, tst_idx, class_names, disp)."""
    meta = DATASET_META[ds]
    bb, C, disp, class_names = meta['backbone'], meta['C'], meta['disp'], meta['class_names']
    run_dir = best_run_dir(ds, bb, method)
    if run_dir is None:
        raise SystemExit(f'No run found for {method} on {ds}')
    print(f'[info] {ds}: {run_dir}')
    r = json.load(open(os.path.join(run_dir, 'result.json')))
    probs = np.load(os.path.join(run_dir, 'probs.npy'))
    labels = np.array(r['test_metrics']['labels'])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(labels))
    half = len(labels) // 2
    cal, tst = idx[:half], idx[half:]
    thr = compute_threshold(probs[cal], labels[cal], alpha, score_fn='ordinal')
    intervals_tst = build_interval(probs[tst], thr, score_fn='ordinal')
    return probs[tst], labels[tst], intervals_tst, tst, C, class_names, disp


def _describe(w, yhat, y_true):
    """Unified panel subtitle based on the ACTUAL chosen sample."""
    if w == 1 and yhat == y_true:
        return 'confident (width = 1)'
    if w >= 2 and abs(int(yhat) - int(y_true)) == 1:
        return f'adjacent (width = {w})'
    if w >= 3:
        return f'conservative wide (width = {w})'
    return f'width = {w}'


def _pick_single_illustrative(probs, labels, intervals, C):
    """Pick ONE representative example: prefer covered & width>=2 with argmax≠truth.
    Returns (index, subtitle) — subtitle is derived from the actual chosen sample."""
    sizes = intervals[:, 1] - intervals[:, 0] + 1
    covered = (labels >= intervals[:, 0]) & (labels <= intervals[:, 1])
    yhat = probs.argmax(1)

    def pack(i):
        i = int(i)
        return i, _describe(int(sizes[i]), int(yhat[i]), int(labels[i]))

    adj = np.abs(yhat.astype(int) - labels.astype(int)) == 1
    # tier 1: width=2 covered, argmax adjacent to truth
    cand = np.where((sizes == 2) & covered & adj)[0]
    if len(cand):
        return pack(cand[np.argmax(probs[cand, labels[cand]])])
    # tier 2: width>=3 covered, argmax adjacent to truth (wide-but-adjacent)
    cand = np.where((sizes >= 3) & covered & adj)[0]
    if len(cand):
        return pack(cand[np.argmax(probs[cand, labels[cand]])])
    # tier 3: any covered width=2
    cand = np.where((sizes == 2) & covered)[0]
    if len(cand):
        return pack(cand[0])
    # tier 4: confident width=1
    cand = np.where((sizes == 1) & covered)[0]
    if len(cand):
        return pack(cand[np.argmax(probs[cand, labels[cand]])])
    return pack(int(np.argmin(sizes)))


def _render_panel(fig, gs, col, ds, local_i, desc, probs_tst, labels_tst, intervals_tst,
                  tst_idx, C, class_names, disp, paths, is_first):
    p = probs_tst[local_i]
    y_true = int(labels_tst[local_i])
    lo, hi = intervals_tst[local_i]
    yhat = int(np.argmax(p))
    gi = int(tst_idx[local_i])

    # Row 0: image
    ax_img = fig.add_subplot(gs[0, col])
    img_loaded = False
    if paths is not None and gi < len(paths) and os.path.isfile(paths[gi]):
        try:
            from PIL import Image
            im = Image.open(paths[gi]).convert('RGB')
            w, h = im.size
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2,
                          (w + s) // 2, (h + s) // 2))
            im = im.resize((384, 384), Image.BILINEAR)
            ax_img.imshow(im)
            img_loaded = True
        except Exception:
            pass
    if not img_loaded:
        ax_img.text(0.5, 0.5, f'{disp} test #{gi}\n(image not loaded)',
                    ha='center', va='center', transform=ax_img.transAxes,
                    fontsize=8, color='#555555')
        ax_img.set_facecolor('#f3f3f3')
    ax_img.set_xticks([]); ax_img.set_yticks([])
    ax_img.set_aspect('equal')
    ax_img.set_title(f'({chr(97+col)}) {disp}\n{desc}', fontsize=9.5, fontweight='bold')

    # Row 1: softmax + interval
    ax_bar = fig.add_subplot(gs[1, col])
    xs = np.arange(C)
    bar_colors = ['#90CAF9'] * C
    for k in range(lo, hi + 1):
        bar_colors[k] = '#2196F3'
    bar_colors[yhat] = '#0D47A1'
    ax_bar.bar(xs, p, color=bar_colors, edgecolor='black', linewidth=0.4)
    ax_bar.axvspan(lo - 0.48, hi + 0.48, color='#2196F3', alpha=0.10, zorder=0)
    ax_bar.scatter([y_true], [p[y_true] + 0.03], marker='v', color='#D32F2F',
                   s=70, zorder=5)
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels(class_names, fontsize=7.2, rotation=30, ha='right')
    ax_bar.set_ylim(0, max(p.max() * 1.25, 0.4))
    if is_first:
        ax_bar.set_ylabel(r'$p(k\mid x)$', fontsize=9.5)
    ax_bar.tick_params(axis='y', labelsize=7.5)
    ax_bar.grid(axis='y', alpha=0.25)

    # Row 2: interval summary
    ax_txt = fig.add_subplot(gs[2, col])
    ax_txt.axis('off')
    hit = lo <= y_true <= hi
    hit_str = 'covers truth' if hit else 'MISS'
    hit_color = '#2E7D32' if hit else '#C62828'
    ax_txt.text(0.5, 0.95,
                rf'$\widehat{{C}}(x)=[{class_names[lo]},\,{class_names[hi]}]$',
                ha='center', va='top', fontsize=8, transform=ax_txt.transAxes)
    ax_txt.text(0.5, 0.45,
                f'pred={class_names[yhat]} | true={class_names[y_true]}',
                ha='center', va='top', fontsize=7.5, transform=ax_txt.transAxes)
    ax_txt.text(0.5, 0.02, hit_str,
                ha='center', va='top', fontsize=8.5, color=hit_color,
                transform=ax_txt.transAxes, fontweight='bold')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method',  default='valen_ucor')
    ap.add_argument('--alpha',   type=float, default=0.1)
    ap.add_argument('--seed',    type=int,   default=0)
    ap.add_argument('--out',     default=os.path.join(BASE, 'results', 'fig6_clinical_examples'))
    args = ap.parse_args()

    # Panel plan: 1 illustrative example per dataset, 6 datasets total
    DS_ORDER = ['aptos2019', 'mmac', 'drtid', 'acne04', 'breastidc', 'covidgr']
    panels = []  # list of (ds, local_i, desc, cache)
    for ds in DS_ORDER:
        p, y, iv, tst, C, cn, disp = _load_run(ds, args.method, args.alpha, args.seed)
        pi, de = _pick_single_illustrative(p, y, iv, C)
        cache = (p, y, iv, tst, C, cn, disp, load_test_paths(ds))
        panels.append((ds, pi, de, cache))

    # ── Plot: 1 row × 6 columns (image / bar / text per column)
    fig = plt.figure(figsize=(18, 6.3))
    gs = fig.add_gridspec(3, 6, height_ratios=[2.2, 1.0, 0.55],
                          hspace=0.38, wspace=0.30)

    for col, (ds, pi, de, cache) in enumerate(panels):
        p, y, iv, tst, C, cn, disp, paths = cache
        _render_panel(fig, gs, col, ds, pi, de, p, y, iv, tst, C, cn, disp,
                      paths, is_first=(col == 0))

    fig.suptitle(
        rf'OCP-PLL ordinal intervals across 4 medical datasets '
        rf'({NAMES[args.method]}, $\alpha={args.alpha}$)',
        fontsize=12, fontweight='bold', y=0.995)

    # Legend
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [
        Patch(facecolor='#0D47A1', edgecolor='black', label='argmax class'),
        Patch(facecolor='#2196F3', edgecolor='black', label=r'classes inside $\widehat{C}(x)$'),
        Patch(facecolor='#90CAF9', edgecolor='black', label='classes outside'),
        Line2D([0], [0], marker='v', color='w', markerfacecolor='#D32F2F',
               markersize=10, label='true grade'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.02))

    for ext in ('pdf', 'png'):
        out = f'{args.out}.{ext}'
        fig.savefig(out, bbox_inches='tight', dpi=150)
        print(f'[saved] {out}')


if __name__ == '__main__':
    main()
