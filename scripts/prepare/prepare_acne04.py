"""
为 ACNE04 生成 instance-dependent partial labels。

流程：
1. 用 PanDerm (ViT-B) 提取 train 特征
2. 训练 logistic regression annotator
3. 按 Algorithm 2 生成候选标签集
4. 保存到 outputs/acne04/panderm/features/partial_labels_model_tau0.3.npy
"""

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from data.dataset import get_acne04_dataset, get_transforms
from models.backbone import build_backbone


def extract_features(backbone, dataset, device, batch_size=32):
    import platform
    nw = 0 if platform.system() == 'Windows' else 4
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=nw, pin_memory=True)
    feats, labs = [], []
    backbone.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc='Extracting features'):
            imgs, labels = batch[0], batch[1]
            f = backbone(imgs.to(device))
            feats.append(f.cpu().numpy())
            labs.append(labels.numpy() if isinstance(labels, torch.Tensor) else labels)
    return np.concatenate(feats), np.concatenate(labs)


def generate_partial_labels(probs, labels, tau=0.3, seed=42):
    rng = np.random.default_rng(seed)
    N, C = probs.shape
    partial = np.zeros((N, C), dtype=np.int64)
    for i in range(N):
        y_i = labels[i]
        partial[i, y_i] = 1
        sum_others = probs[i].sum() - probs[i, y_i]
        for j in range(C):
            if j == y_i:
                continue
            p_norm = probs[i, j] / (sum_others + 1e-9)
            p_flip = min(p_norm * (C - 1) * tau, 1.0)
            if rng.binomial(1, p_flip):
                partial[i, j] = 1
    return partial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--acne04_dir', default='datasets/ACNE04')
    parser.add_argument('--panderm_ckpt', default='checkpoints/panderm/panderm_bb_data6_checkpoint-499.pth')
    parser.add_argument('--tau', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'

    # 加载 PanDerm
    print('Loading PanDerm backbone...')
    backbone, feat_dim = build_backbone('panderm', checkpoint_path=args.panderm_ckpt, device=device)
    print(f'Feature dim: {feat_dim}')

    # 提取 train 特征
    train_ds = get_acne04_dataset(args.acne04_dir, 'train', transform=get_transforms('val'))
    features, labels = extract_features(backbone, train_ds, device)
    print(f'Features: {features.shape}, Labels: {labels.shape}')

    # Logistic regression annotator
    print('Training linear annotator...')
    feat_norm = normalize(features)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42, class_weight='balanced')
    clf.fit(feat_norm, labels)
    probs = clf.predict_proba(feat_norm)
    acc = (clf.predict(feat_norm) == labels).mean()
    print(f'Annotator train accuracy: {acc:.4f}')

    # 生成 partial labels
    partial = generate_partial_labels(probs, labels, tau=args.tau, seed=args.seed)

    # 统计
    N, C = partial.shape
    avg = partial.sum(axis=1).mean()
    print(f'\nPartial label stats: {N} samples, avg candidates: {avg:.2f}')
    for c in range(C):
        mask = labels == c
        print(f'  Class {c}: {mask.sum()} samples, avg candidates = {partial[mask].sum(axis=1).mean():.2f}')
    single = (partial.sum(axis=1) == 1).sum()
    print(f'Single-label samples: {single} ({single/N*100:.1f}%)')

    # 保存
    out_dir = 'outputs/acne04/panderm/features'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'partial_labels_model_tau{args.tau}.npy')
    np.save(out_path, partial)
    np.save(os.path.join(out_dir, 'features.npy'), features)
    np.save(os.path.join(out_dir, 'labels.npy'), labels)
    print(f'\nSaved: {out_path}  {partial.shape}')


if __name__ == '__main__':
    main()
