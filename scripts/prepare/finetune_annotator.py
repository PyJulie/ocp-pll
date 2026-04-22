"""
Step 2（正式）: Fine-tune backbone 作为 annotator。

在全量数据上训练一个全监督分类器，用于后续生成高质量的 PLL 候选标签。
训练完成后保存最佳 checkpoint，供 generate_pll.py 使用。

用法:
    python finetune_annotator.py --backbone retfound   # 默认
    python finetune_annotator.py --backbone resnet18
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import (get_messidor2_dataset, get_papila_dataset,
                          get_glaucoma_fundus_dataset, get_aptos2019_dataset,
                          get_mmac_dataset, get_covidgr_dataset,
                          get_kneeoa_dataset, get_sicapv2_dataset,
                          get_breastidc_dataset, get_transforms)


# ──────────────────────────────────────────────
# 模型构建
# ──────────────────────────────────────────────

def build_model(backbone, retfound_path, checkpoint_path, num_classes, device):
    if backbone == 'resnet18':
        from torchvision.models import resnet18, ResNet18_Weights
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(512, num_classes)
        print('Using ResNet-18 (ImageNet pretrained)')
        return model.to(device)

    if backbone == 'resnet50':
        from torchvision.models import resnet50, ResNet50_Weights
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(2048, num_classes)
        print('Using ResNet-50 (ImageNet pretrained)')
        return model.to(device)

    if backbone == 'uni':
        import timm
        model = timm.create_model(
            'vit_large_patch16_224',
            pretrained=False, img_size=224, patch_size=16,
            init_values=1e-5, num_classes=num_classes, dynamic_img_size=True,
        )
        raw_sd = torch.load(checkpoint_path, map_location='cpu')
        msg = model.load_state_dict(raw_sd, strict=False)
        print(f'Loaded UNI: missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}')
        return model.to(device)

    if backbone == 'raddino':
        import timm
        model = timm.create_model(
            'vit_base_patch14_dinov2.lvd142m',
            pretrained=False, img_size=518, num_classes=num_classes,
        )
        raw_sd = torch.load(checkpoint_path, map_location='cpu')
        if any(k.startswith('model.') for k in raw_sd):
            raw_sd = {k.replace('model.', ''): v for k, v in raw_sd.items()}
        msg = model.load_state_dict(raw_sd, strict=False)
        print(f'Loaded RAD-DINO: missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}')
        return model.to(device)

    # retfound
    sys.path.insert(0, retfound_path)
    import timm

    model = timm.create_model(
        'vit_large_patch14_dinov2.lvd142m',
        pretrained=False,
        img_size=224,
        num_classes=num_classes,
    )

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint['teacher']
    state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
    state_dict.pop('pos_embed', None)
    msg = model.load_state_dict(state_dict, strict=False)
    print(f'Loaded RETFound: missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}')

    return model.to(device)


# ──────────────────────────────────────────────
# 训练 / 验证
# ──────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0., 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0., 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='messidor2',
                        choices=['messidor2', 'papila', 'glaucoma_fundus', 'aptos2019', 'mmac', 'covidgr', 'kneeoa', 'sicapv2', 'breastidc'])
    parser.add_argument('--backbone', default='retfound', choices=['retfound', 'resnet18', 'resnet50', 'raddino', 'uni'],
                        help='annotator backbone')
    parser.add_argument('--retfound_path', default='checkpoints/retfound')
    parser.add_argument('--checkpoint',    default='checkpoints/retfound/RETFound_dinov2_meh.pth')
    parser.add_argument('--messidor2_dir',       default='datasets/MESSIDOR2')
    parser.add_argument('--papila_dir',          default='datasets/PAPILA')
    parser.add_argument('--glaucoma_fundus_dir', default='datasets/Glaucoma_fundus')
    parser.add_argument('--aptos2019_dir',       default='datasets/APTOS2019')
    parser.add_argument('--mmac_dir',            default='datasets/MMAC')
    parser.add_argument('--covidgr_dir',         default='datasets/COVIDGR')
    parser.add_argument('--kneeoa_dir',          default='datasets/KneeOA')
    parser.add_argument('--sicapv2_dir',         default='datasets/SICAPv2')
    parser.add_argument('--breastidc_dir',       default='datasets/BreastIDC')
    parser.add_argument('--raddino_ckpt',        default='checkpoints/raddino/raddino_vitb14.pth')
    parser.add_argument('--uni_ckpt',             default='checkpoints/uni/pytorch_model.bin')
    parser.add_argument('--output_dir', default=None,
                        help='默认自动推导为 outputs/{dataset}/{backbone}/annotator')
    parser.add_argument('--epochs',     type=int,   default=50)
    parser.add_argument('--batch_size', type=int,   default=16)
    parser.add_argument('--lr',         type=float, default=1e-5,
                        help='backbone 学习率，小数据集需要很小')
    parser.add_argument('--lr_head',    type=float, default=1e-3,
                        help='分类头用更大的学习率')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='线性 warmup 轮数')
    parser.add_argument('--freeze_backbone', action='store_true',
                        help='冻结 backbone，只训练分类头')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--num_workers',  type=int, default=4)
    parser.add_argument('--gpu',          type=int, default=0,
                        help='使用的 GPU 编号（默认 0）')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--patience', type=int, default=10,
                        help='early stopping：val acc 连续多少 epoch 不提升则停止')
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = f'outputs/{args.dataset}/{args.backbone}/annotator'
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    img_size = 518 if args.backbone == 'raddino' else 224
    print(f'Dataset: {args.dataset} | Backbone: {args.backbone} | Device: {device} | img_size: {img_size}')

    # 数据集
    if args.dataset == 'messidor2':
        train_ds = get_messidor2_dataset(args.messidor2_dir, split='train',
                                         transform=get_transforms('train', img_size))
        val_ds   = get_messidor2_dataset(args.messidor2_dir, split='val',
                                         transform=get_transforms('val', img_size))
    elif args.dataset == 'papila':
        train_ds = get_papila_dataset(args.papila_dir, split='train',
                                      transform=get_transforms('train', img_size))
        val_ds   = get_papila_dataset(args.papila_dir, split='val',
                                      transform=get_transforms('val', img_size))
    elif args.dataset == 'glaucoma_fundus':
        train_ds = get_glaucoma_fundus_dataset(args.glaucoma_fundus_dir, split='train',
                                               transform=get_transforms('train', img_size))
        val_ds   = get_glaucoma_fundus_dataset(args.glaucoma_fundus_dir, split='val',
                                               transform=get_transforms('val', img_size))
    elif args.dataset == 'aptos2019':
        train_ds = get_aptos2019_dataset(args.aptos2019_dir, split='train',
                                         transform=get_transforms('train', img_size))
        val_ds   = get_aptos2019_dataset(args.aptos2019_dir, split='val',
                                         transform=get_transforms('val', img_size))
    elif args.dataset == 'mmac':
        train_ds = get_mmac_dataset(args.mmac_dir, split='train',
                                    transform=get_transforms('train', img_size))
        val_ds   = get_mmac_dataset(args.mmac_dir, split='val',
                                    transform=get_transforms('val', img_size))
    elif args.dataset == 'covidgr':
        train_ds = get_covidgr_dataset(args.covidgr_dir, split='train',
                                       transform=get_transforms('train', img_size))
        val_ds   = get_covidgr_dataset(args.covidgr_dir, split='val',
                                       transform=get_transforms('val', img_size))
    elif args.dataset == 'kneeoa':
        train_ds = get_kneeoa_dataset(args.kneeoa_dir, split='train',
                                      transform=get_transforms('train', img_size))
        val_ds   = get_kneeoa_dataset(args.kneeoa_dir, split='val',
                                      transform=get_transforms('val', img_size))
    elif args.dataset == 'sicapv2':
        train_ds = get_sicapv2_dataset(args.sicapv2_dir, split='train',
                                       transform=get_transforms('train', img_size))
        val_ds   = get_sicapv2_dataset(args.sicapv2_dir, split='val',
                                       transform=get_transforms('val', img_size))
    elif args.dataset == 'breastidc':
        train_ds = get_breastidc_dataset(args.breastidc_dir, split='train',
                                          transform=get_transforms('train', img_size))
        val_ds   = get_breastidc_dataset(args.breastidc_dir, split='val',
                                          transform=get_transforms('val', img_size))
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')

    print(f'Train: {len(train_ds)} | Val: {len(val_ds)}')
    print(f'Train dist: {train_ds.get_class_counts()}')

    # 类别加权（缓解不均衡）
    counts = np.bincount(train_ds.labels)
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(counts)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # 模型
    num_classes = {'messidor2': 5, 'papila': 3, 'glaucoma_fundus': 3, 'aptos2019': 5, 'mmac': 5, 'covidgr': 5, 'kneeoa': 5, 'sicapv2': 4, 'breastidc': 3}[args.dataset]
    ckpt_map = {'raddino': args.raddino_ckpt, 'uni': args.uni_ckpt}
    ckpt = ckpt_map.get(args.backbone, args.checkpoint)
    model = build_model(args.backbone, args.retfound_path, ckpt, num_classes, device)

    # ResNet 用 'fc'，RETFound/RAD-DINO 用 'head' 作为分类头名称
    head_kw = 'fc' if args.backbone in ('resnet18', 'resnet50') else 'head'

    # 冻结 backbone 或分层学习率
    if args.freeze_backbone:
        for n, p in model.named_parameters():
            if head_kw not in n:
                p.requires_grad_(False)
        head_params = [p for n, p in model.named_parameters() if head_kw in n]
        optimizer = torch.optim.AdamW(head_params, lr=args.lr_head,
                                      weight_decay=args.weight_decay)
        print('Backbone frozen, training head only.')
    else:
        backbone_params = [p for n, p in model.named_parameters() if head_kw not in n]
        head_params     = [p for n, p in model.named_parameters() if head_kw in n]
        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': args.lr},
            {'params': head_params,     'lr': args.lr_head},
        ], weight_decay=args.weight_decay)

    # warmup + cosine decay
    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / args.warmup_epochs
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 训练
    best_val_acc = 0.
    no_improve   = 0
    best_ckpt = os.path.join(args.output_dir, 'best_annotator.pth')

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        flag = ''
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve   = 0
            torch.save({'model': model.state_dict(), 'epoch': epoch,
                        'val_acc': val_acc, 'backbone': args.backbone}, best_ckpt)
            flag = ' ← best'
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f'Epoch {epoch:3d} | '
                  f'train loss={train_loss:.4f} acc={train_acc:.4f} | '
                  f'val loss={val_loss:.4f} acc={val_acc:.4f}{flag}'
                  f' [no improve: {no_improve}/{args.patience}]')

        if no_improve >= args.patience:
            print(f'\nEarly stopping at epoch {epoch} (no improvement for {args.patience} epochs)')
            break

    print(f'\nBest val acc: {best_val_acc:.4f}')
    print(f'Saved: {best_ckpt}')


if __name__ == '__main__':
    main()
