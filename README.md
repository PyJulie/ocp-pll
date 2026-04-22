# OCP-PLL: Ordinal Conformal Partial-Label Learning for Medical Image Grading

Reference implementation for the paper **"Ordinal Conformal Partial-Label
Learning for Medical Image Grading"** (under submission).

OCP-PLL equips any partial-label classifier with contiguous ordinal-interval
predictions and finite-sample coverage. The ordinal-aware nonconformity score
produces connected intervals by construction, so argmax-anchored interval
prediction preserves coverage without post-hoc projection. An optional UCOR
plug-in replaces the fixed-$\sigma$ Gaussian kernels of prior ordinal PLL
methods with a learnable unimodal-constrained alternative that removes the
need for a $\sigma$ grid search.

## Repository layout

```
.
├── train.py                    # Main training entry point
├── methods/                    # 19 PLL method implementations + UCOR kernel
│   ├── learned_unimodal_kernel.py    # UCOR kernel module
│   ├── rc_cc.py   proden.py   pop.py       # PLL baselines
│   ├── valen.py   idgp.py     cavl.py      # ...
│   ├── able.py    cad.py      dirk.py      # ...
│   ├── lws.py     pico.py     cel.py       # ...
│   ├── pop_ord.py    valen_ord.py    idgp_ord.py     # fixed-σ Ord plug-ins
│   └── pop_ucor.py   valen_ucor.py   idgp_ucor.py    # learnable UCOR plug-ins
│
├── models/
│   └── backbone.py             # RetFound / PanDerm / UNI / RadDINO wrappers
│
├── data/
│   ├── dataset.py              # Loaders for the 8 benchmark datasets
│   ├── generate_pll.py         # Instance-dependent candidate-set generation (τ=0.3)
│   └── generate_pll_uniform.py # Uniform-random candidate-set generation (ablation)
│
└── scripts/
    ├── prepare/                # Feature extraction + annotator training for PLL generation
    └── analyze/                # Conformal calibration, bootstrap CIs, table/figure builders
```

## Setup

```bash
conda create -n ocp-pll python=3.10 -y
conda activate ocp-pll
pip install -r requirements.txt
```

### Pre-trained backbones

Download each foundation-model checkpoint from its official release and place
under `checkpoints/<name>/`:

| Backbone | Used for | Source |
|---|---|---|
| RetFound   | ophthalmic (5 datasets) | https://github.com/rmaphoh/RETFound_MAE |
| PanDerm    | ACNE04 (dermatology)    | https://github.com/SiyuanYan1/PanDerm |
| UNI        | BreastIDC (pathology)   | https://huggingface.co/MahmoodLab/UNI |
| RadDINO    | COVIDGR (radiology)     | https://huggingface.co/microsoft/rad-dino |

Paths default to `checkpoints/<name>/...`; override via `--retfound_ckpt`
etc. See `train.py --help`.

### Datasets

Download each dataset to `datasets/<NAME>/`. The 8 datasets are public:

- Glaucoma fundus (G1020) — <https://doi.org/10.1109/IJCNN48605.2020.9207664>
- PAPILA — <https://doi.org/10.1038/s41597-022-01388-1>
- APTOS 2019 — <https://www.kaggle.com/c/aptos2019-blindness-detection>
- MMAC — <https://mmac.grand-challenge.org/>
- DRTiD — <https://github.com/FDU-VTS/DRTiD>
- ACNE04 — <https://github.com/xpwu95/LDL>
- BreastIDC — <https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images>
- COVIDGR — <https://github.com/ari-dasci/OD-covidgr>

## Usage

### 1. Generate partial-label candidate sets

```bash
# Train an annotator (clean-label classifier) on each dataset
python scripts/prepare/finetune_annotator.py --dataset aptos2019 --backbone retfound

# Generate instance-dependent candidate sets at τ=0.3 (main protocol)
python data/generate_pll.py --mode model --dataset aptos2019 --backbone retfound --tau 0.3
```

### 2. Train a PLL method

```bash
# Non-ordinal baseline (POP)
python train.py --method pop --dataset aptos2019 --backbone retfound --seed 42

# UCOR plug-in (VALEN-UCOR)
python train.py --method valen_ucor --dataset aptos2019 --backbone retfound \
    --seed 42 --sigma 1.5 --warmup_epochs 5 \
    --ucor_aux_lambda 0.1 --ucor_kernel_lr 1e-2
```

Each run writes `best.pth`, `probs.npy`, and `result.json` to
`outputs/<dataset>/<backbone>/results/<method>_<backbone>_seed<s>_<timestamp>/`.

### 3. Reproduce the full benchmark

The full benchmark is 13 non-ordinal baselines + 3 fixed-$\sigma$ Ord plug-ins
+ 3 UCOR plug-ins across 8 datasets. Each run is a single invocation of
`train.py` with the corresponding `--method`, `--dataset`, and `--backbone`.
Ordinal and UCOR variants additionally sweep three $\sigma$ values
$\{0.5, 1.0, 1.5\}$ paired with a method-specific second hyperparameter,
giving six configurations per (method, dataset). All runs use `--seed 42`.

### 4. Conformal evaluation

```bash
# Cal-selected interval size + coverage per (method, dataset)
python scripts/analyze/conformal_cal_select.py

# Bootstrap 95% CIs
python scripts/analyze/conformal_cal_select_bootstrap.py

# Paired-bootstrap significance + BH-FDR correction
python scripts/analyze/paired_bootstrap_cal_select.py
python scripts/analyze/bh_fdr_paired.py

# Main-text figures
python scripts/analyze/fig_figures_v2.py
python scripts/analyze/kernel_shapes_cal_selected.py
python scripts/analyze/fig_clinical_examples.py
```

### 5. Interval prediction at inference time

```python
import numpy as np
from scripts.analyze.conformal_pll import compute_threshold, build_interval

# On a held-out calibration set with true labels y_cal:
thr = compute_threshold(probs_cal, y_cal, alpha=0.1, score_fn='ordinal')

# On a new test sample with softmax probs p ∈ Delta^{C-1}:
intervals = build_interval(probs_test, thr, score_fn='ordinal')  # (N, 2): [lo, hi]
```

The `build_interval` function returns an argmax-anchored contiguous ordinal
interval $[\ell, u]$ that satisfies the finite-sample coverage guarantee at
level $1 - \alpha$ (see Theorem 3.1 of the paper).

## Citation

```bibtex
@article{ocppll2026,
  title   = {Ordinal Conformal Partial-Label Learning for Medical Image Grading},
  author  = {TODO},
  journal = {under submission},
  year    = {2026}
}
```

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
