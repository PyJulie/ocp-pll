"""
生成 Instance-Dependent 候选标签集（复现论文 Algorithm 2）。

流程:
    1. 用在干净数据上训练好的模型（annotator）预测每个样本的类别后验概率
    2. 根据后验概率计算 flip probability，采样生成候选标签集
    3. 保存为 partial_labels_{backbone}_model_tau{tau}.npy，shape (N, C)，值为 0/1

用法:
    # 方式A：逻辑回归（快速验证，基于预提取特征）
    python data/generate_pll.py --mode linear --backbone retfound \
        --features outputs/features/retfound_features.npy \
        --labels   outputs/features/retfound_labels.npy

    # 方式B：fine-tuned RETFound（正式）
    python data/generate_pll.py --mode model --backbone retfound \
        --annotator_ckpt outputs/annotator/best_annotator_retfound.pth \
        --tau 0.3

    # 方式C：fine-tuned ResNet-18
    python data/generate_pll.py --mode model --backbone resnet18 \
        --annotator_ckpt outputs/annotator/best_annotator_resnet18.pth \
        --tau 0.3
"""

import argparse
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize


def generate_partial_labels(probs: np.ndarray,
                             labels: np.ndarray,
                             tau: float,
                             seed: int = 42) -> np.ndarray:
    """复现论文 Algorithm 2。"""
    rng = np.random.default_rng(seed)
    N, C = probs.shape
    partial_labels = np.zeros((N, C), dtype=np.int64)

    for i in range(N):
        y_i = labels[i]
        partial_labels[i, y_i] = 1
        sum_others = probs[i].sum() - probs[i, y_i]
        for j in range(C):
            if j == y_i:
                continue
            p_norm = probs[i, j] / (sum_others + 1e-9)
            p_flip = min(p_norm * (C - 1) * tau, 1.0)
            if rng.binomial(1, p_flip):
                partial_labels[i, j] = 1

    return partial_labels


def get_probs_linear(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    print('Training linear annotator...')
    feat_norm = normalize(features)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42, class_weight='balanced')
    clf.fit(feat_norm, labels)
    probs = clf.predict_proba(feat_norm)
    acc = (clf.predict(feat_norm) == labels).mean()
    print(f'Annotator train accuracy: {acc:.4f}')
    return probs


def get_probs_model(annotator_ckpt: str, backbone: str, retfound_path: str,
                    checkpoint: str, dataset: str,
                    messidor2_dir: str = None,
                    papila_dir: str = None,
                    glaucoma_fundus_dir: str = None,
                    aptos2019_dir: str = None,
                    mmac_dir: str = None,
                    covidgr_dir: str = None,
                    kneeoa_dir: str = None,
                    sicapv2_dir: str = None,
                    breastidc_dir: str = None,
                    gpu: int = 0) -> np.ndarray:
    """用 fine-tuned 模型对全量数据推理，返回 softmax 后验概率。"""
    num_classes = {'messidor2': 5, 'papila': 3, 'glaucoma_fundus': 3, 'aptos2019': 5, 'mmac': 5, 'covidgr': 5, 'kneeoa': 5, 'sicapv2': 4, 'breastidc': 3}[dataset]
    ckpt = torch.load(annotator_ckpt, map_location='cpu')

    if backbone == 'resnet18':
        from torchvision.models import resnet18
        import torch.nn as nn
        model = resnet18(weights=None)
        model.fc = nn.Linear(512, num_classes)
    elif backbone == 'raddino':
        import timm
        model = timm.create_model(
            'vit_base_patch14_dinov2.lvd142m',
            pretrained=False, img_size=518, num_classes=num_classes,
        )
    elif backbone == 'uni':
        import timm
        model = timm.create_model(
            'vit_large_patch16_224',
            pretrained=False, img_size=224, patch_size=16,
            init_values=1e-5, num_classes=num_classes, dynamic_img_size=True,
        )
    else:
        sys.path.insert(0, retfound_path)
        import timm
        model = timm.create_model(
            'vit_large_patch14_dinov2.lvd142m',
            pretrained=False,
            img_size=224,
            num_classes=num_classes,
        )

    model.load_state_dict(ckpt['model'])
    print(f'Loaded {backbone} annotator from epoch {ckpt["epoch"]}, val_acc={ckpt["val_acc"]:.4f}')
    model.eval()

    device = f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    # 全量数据
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data.dataset import (get_messidor2_dataset, get_papila_dataset,
                              get_glaucoma_fundus_dataset, get_aptos2019_dataset,
                              get_mmac_dataset, get_covidgr_dataset,
                              get_kneeoa_dataset, get_sicapv2_dataset,
                              get_breastidc_dataset, get_transforms)
    img_size = 518 if backbone == 'raddino' else 224
    tf_val = get_transforms('val', img_size)
    if dataset == 'papila':
        ds = get_papila_dataset(papila_dir, split='all', transform=tf_val)
    elif dataset == 'glaucoma_fundus':
        ds = get_glaucoma_fundus_dataset(glaucoma_fundus_dir, split='all', transform=tf_val)
    elif dataset == 'aptos2019':
        ds = get_aptos2019_dataset(aptos2019_dir, split='all', transform=tf_val)
    elif dataset == 'mmac':
        ds = get_mmac_dataset(mmac_dir, split='all', transform=tf_val)
    elif dataset == 'covidgr':
        ds = get_covidgr_dataset(covidgr_dir, split='all', transform=tf_val)
    elif dataset == 'kneeoa':
        ds = get_kneeoa_dataset(kneeoa_dir, split='all', transform=tf_val)
    elif dataset == 'sicapv2':
        ds = get_sicapv2_dataset(sicapv2_dir, split='all', transform=tf_val)
    elif dataset == 'breastidc':
        ds = get_breastidc_dataset(breastidc_dir, split='all', transform=tf_val)
    else:
        ds = get_messidor2_dataset(messidor2_dir, split='all', transform=tf_val)
    loader = DataLoader(ds, batch_size=32, shuffle=False,
                        num_workers=4, pin_memory=True)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc='Inferring annotator'):
            logits = model(imgs.to(device))
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    probs  = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds  = probs.argmax(axis=1)
    acc = (preds == labels).mean()
    print(f'Annotator full-dataset accuracy: {acc:.4f}')
    return probs, labels


def print_stats(partial_labels: np.ndarray, labels: np.ndarray):
    N, C = partial_labels.shape
    avg = partial_labels.sum(axis=1).mean()
    print(f'\n--- Candidate Label Statistics ---')
    print(f'Total samples : {N}')
    print(f'Avg candidates: {avg:.2f}')
    for c in range(C):
        mask = labels == c
        print(f'  Class {c}: {mask.sum()} samples, avg candidates = {partial_labels[mask].sum(axis=1).mean():.2f}')
    single = (partial_labels.sum(axis=1) == 1).sum()
    print(f'Single-label samples: {single} ({single/N*100:.1f}%)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',     default='model', choices=['linear', 'model'])
    parser.add_argument('--dataset',  default='messidor2',
                        choices=['messidor2', 'papila', 'glaucoma_fundus', 'aptos2019', 'mmac', 'covidgr', 'kneeoa', 'sicapv2', 'breastidc'])
    parser.add_argument('--backbone', default='retfound', choices=['retfound', 'resnet18', 'raddino', 'uni'])
    # linear mode
    parser.add_argument('--features', default=None)
    parser.add_argument('--labels',   default=None)
    # model mode
    parser.add_argument('--annotator_ckpt', default=None)
    parser.add_argument('--retfound_path',  default='checkpoints/retfound')
    parser.add_argument('--retfound_ckpt',  default='checkpoints/retfound/RETFound_dinov2_meh.pth')
    parser.add_argument('--messidor2_dir',       default='datasets/MESSIDOR2')
    parser.add_argument('--papila_dir',          default='datasets/PAPILA')
    parser.add_argument('--glaucoma_fundus_dir', default='datasets/Glaucoma_fundus')
    parser.add_argument('--aptos2019_dir',       default='datasets/APTOS2019')
    parser.add_argument('--mmac_dir',            default='datasets/MMAC')
    parser.add_argument('--covidgr_dir',         default='datasets/COVIDGR')
    parser.add_argument('--kneeoa_dir',          default='datasets/KneeOA')
    parser.add_argument('--sicapv2_dir',         default='datasets/SICAPv2')
    parser.add_argument('--breastidc_dir',       default='datasets/BreastIDC')
    # common
    parser.add_argument('--tau',        type=float, default=0.3)
    parser.add_argument('--seed',       type=int,   default=42)
    parser.add_argument('--gpu',        type=int,   default=0,
                        help='使用的 GPU 编号（默认 0）')
    parser.add_argument('--output_dir', default=None,
                        help='默认自动推导为 outputs/{dataset}/{backbone}/features')
    args = parser.parse_args()

    # 自动推导路径
    base_dir = f'outputs/{args.dataset}/{args.backbone}'
    if args.output_dir is None:
        args.output_dir = f'{base_dir}/features'
    if args.features is None:
        args.features = f'{base_dir}/features/features.npy'
    if args.labels is None:
        args.labels = f'{base_dir}/features/labels.npy'
    if args.annotator_ckpt is None:
        args.annotator_ckpt = f'{base_dir}/annotator/best_annotator.pth'

    os.makedirs(args.output_dir, exist_ok=True)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == 'linear':
        features = np.load(args.features)
        labels   = np.load(args.labels)
        print(f'Loaded features: {features.shape}')
        probs = get_probs_linear(features, labels)
    else:
        probs, labels = get_probs_model(
            args.annotator_ckpt, args.backbone, args.retfound_path,
            args.retfound_ckpt, args.dataset,
            messidor2_dir=args.messidor2_dir,
            papila_dir=args.papila_dir,
            glaucoma_fundus_dir=args.glaucoma_fundus_dir,
            aptos2019_dir=args.aptos2019_dir,
            mmac_dir=args.mmac_dir,
            covidgr_dir=args.covidgr_dir,
            kneeoa_dir=args.kneeoa_dir,
            sicapv2_dir=args.sicapv2_dir,
            breastidc_dir=args.breastidc_dir,
            gpu=args.gpu,
        )

    partial_labels = generate_partial_labels(probs, labels, tau=args.tau, seed=args.seed)
    print_stats(partial_labels, labels)

    # 统一文件名：partial_labels_model_tau{tau}.npy（路径已含 dataset/backbone 层级）
    out = os.path.join(args.output_dir, f'partial_labels_model_tau{args.tau}.npy')
    np.save(out, partial_labels)
    np.save(os.path.join(args.output_dir, 'labels.npy'), labels)
    print(f'\nSaved: {out}  {partial_labels.shape}')


if __name__ == '__main__':
    main()
