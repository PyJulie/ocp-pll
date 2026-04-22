"""
提取 backbone 特征，保存为 .npy。

用法:
    python extract_features.py --dataset messidor2 --backbone retfound
    python extract_features.py --dataset papila    --backbone resnet18
"""

import argparse
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import get_messidor2_dataset, get_papila_dataset, get_transforms
from models.backbone import build_backbone


@torch.no_grad()
def extract(model, dataloader, device):
    all_features, all_labels = [], []
    for batch in tqdm(dataloader, desc='Extracting'):
        imgs, labels = batch[0].to(device), batch[1]
        feats = model(imgs)
        all_features.append(feats.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_features), np.concatenate(all_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',  default='messidor2', choices=['messidor2', 'papila'])
    parser.add_argument('--backbone', default='retfound',  choices=['retfound', 'resnet18', 'resnet50'])
    parser.add_argument('--messidor2_dir', default='F:/research/projects/medical-idpll/datasets/messidor2')
    parser.add_argument('--papila_dir',    default='F:/research/projects/medical-idpll/datasets/PAPILA')
    parser.add_argument('--retfound_path', default='F:/research/projects/medical-idpll/checkpoints/retfound')
    parser.add_argument('--retfound_ckpt', default='F:/research/projects/medical-idpll/checkpoints/retfound/RETFound_dinov2_meh.pth')
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--batch_size',  type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = f'outputs/{args.dataset}/{args.backbone}/features'
    os.makedirs(args.output_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Dataset: {args.dataset} | Backbone: {args.backbone} | Device: {device}')

    transform = get_transforms('val')
    if args.dataset == 'messidor2':
        dataset = get_messidor2_dataset(args.messidor2_dir, split='all', transform=transform)
    else:
        dataset = get_papila_dataset(args.papila_dir, split='all', transform=transform)

    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers, pin_memory=True)
    print(f'Total samples: {len(dataset)} | Class dist: {dataset.get_class_counts()}')

    backbone, feat_dim = build_backbone(args.backbone, args.retfound_path, args.retfound_ckpt, device)
    backbone.eval()
    print(f'Feature dim: {feat_dim}')

    features, labels = extract(backbone, loader, device)

    np.save(os.path.join(args.output_dir, 'features.npy'), features)
    np.save(os.path.join(args.output_dir, 'labels.npy'),   labels)
    print(f'\nSaved: {args.output_dir}/features.npy  {features.shape}')
    print(f'Saved: {args.output_dir}/labels.npy    {labels.shape}')


if __name__ == '__main__':
    main()
