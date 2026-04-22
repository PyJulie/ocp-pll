"""
统一训练入口。支持所有 PLL 方法：rc / cc / proden / able / dirk / cad / lws /
cavl / pico / pop / idgp / cel / valen / oapll

用法:
    python train.py --method rc
    python train.py --method oapll
    python train.py --method oapll --sigma 1.0 --lambda_ord 1.0
"""

import argparse
import os
import sys
import copy
import json
import warnings
import numpy as np
import torch

# 过滤已知无害的警告
warnings.filterwarnings('ignore', message='.*weights_only.*')
warnings.filterwarnings('ignore', message='.*use_reentrant.*')
warnings.filterwarnings('ignore', message='.*None of the inputs have requires_grad.*')
warnings.filterwarnings('ignore', message='.*torch.cpu.amp.autocast.*')
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from datetime import datetime
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, cohen_kappa_score

from data.dataset import (get_messidor2_dataset, get_papila_dataset,
                          get_glaucoma_fundus_dataset, get_aptos2019_dataset,
                          get_mmac_dataset, get_drtid_dataset, get_acne04_dataset,
                          get_covidgr_dataset, get_kneeoa_dataset,
                          get_sicapv2_dataset, get_breastidc_dataset,
                          get_transforms)
from models.backbone import build_backbone


# ── DataLoader worker seed（module-level，Windows spawn 可 pickle）──
def seed_worker(worker_id):
    import random
    worker_seed = torch.initial_seed() % 2 ** 32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


# ── 模型：backbone + 分类头 ───────────────────────────────────────

def build_model(backbone_name, feat_dim, num_classes, retfound_path, ckpt_path, device):
    backbone, feat_dim = build_backbone(backbone_name, retfound_path, ckpt_path, device)
    classifier = nn.Linear(feat_dim, num_classes).to(device)
    return backbone, classifier, feat_dim


# ── Dataset with index ────────────────────────────────────────────

class IndexedDataset(torch.utils.data.Dataset):
    """在原始 dataset 基础上额外返回样本索引（PRODEN / ABLE 需要）。"""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        if len(item) == 3:
            img, label, partial = item
            return img, label, partial, idx
        else:
            img, label = item
            return img, label, idx


# ── 评估 ─────────────────────────────────────────────────────────

def _compute_ece(probs, labels, n_bins=10):
    """Expected Calibration Error（分 n_bins 个置信度区间）。
    probs: (N,) 最大 softmax 概率；labels: (N,) bool 是否预测正确。
    """
    bin_edges = np.linspace(0., 1., n_bins + 1)
    ece = 0.
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        avg_conf = probs[mask].mean()
        avg_acc  = labels[mask].mean()          # fraction correct in bin
        ece += mask.sum() / len(probs) * abs(avg_conf - avg_acc)
    return float(ece)


@torch.no_grad()
def evaluate(backbone, classifier, loader, device):
    backbone.eval()
    classifier.eval()
    all_preds, all_labels, all_probs = [], [], []
    for batch in loader:
        imgs, labels = batch[0].to(device), batch[1].to(device)
        logits  = classifier(backbone(imgs))
        softmax = torch.softmax(logits, dim=1)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.append(softmax.cpu().numpy())

    y_true  = np.array(all_labels)
    y_pred  = np.array(all_preds)
    y_prob  = np.vstack(all_probs)              # (N, C)
    n_cls   = y_prob.shape[1]

    # ── Accuracy ────────────────────────────────────────────────────
    acc_micro = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_cls)))
    per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    acc_macro = float(per_class_acc.mean())

    # ── F1 ──────────────────────────────────────────────────────────
    f1_micro = f1_score(y_true, y_pred, average='micro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)

    # ── Sensitivity / Specificity ────────────────────────────────────
    sens_per   = recall_score(y_true, y_pred, average=None,
                              labels=list(range(n_cls)), zero_division=0)
    sens_macro = float(sens_per.mean())
    spec_per   = []
    for c in range(n_cls):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - cm[c, :].sum() - fp
        spec_per.append(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.)
    spec_macro = float(np.mean(spec_per))

    # ── Val CE Loss（用 GT 标签，方法无关；比 macro acc 更平滑，适合 early stopping）
    ce_loss = float(-np.log(
        y_prob[np.arange(len(y_true)), y_true].clip(min=1e-9)
    ).mean())

    # ── Mean Ordinal Distance Error (MODE) ──────────────────────────
    # 衡量预测与真实 grade 的有序距离，越低越好
    # 对有序分级（DR: 0-4，Glaucoma: 0-2）比 accuracy 更有信息量
    mode = float(np.mean(np.abs(y_pred.astype(int) - y_true.astype(int))))

    # ── Top-2 Accuracy ──────────────────────────────────────────────
    # 真实标签是否在 top-2 预测里（边界样本评估关键指标）
    top2_idx   = np.argsort(y_prob, axis=1)[:, -2:]      # (N, 2)
    top2_acc   = float(np.mean(
        [y_true[i] in top2_idx[i] for i in range(len(y_true))]
    ))

    # ── Quadratic Weighted Kappa (QWK) ──────────────────────────────
    # DR 竞赛标准指标；有序分级任务的标准评估，比 accuracy 更受 reviewers 认可
    try:
        qwk = float(cohen_kappa_score(y_true, y_pred, weights='quadratic'))
    except Exception:
        qwk = 0.

    # ── ECE + 校准 bins（供可靠性图使用）────────────────────────────
    max_conf   = y_prob.max(axis=1)                       # (N,) 最大 softmax 概率
    is_correct = (y_pred == y_true).astype(float)
    ece        = _compute_ece(max_conf, is_correct)

    calib_bins = []
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (max_conf >= lo) & (max_conf < hi)
        n    = int(mask.sum())
        calib_bins.append({
            'lo': round(float(lo), 1), 'hi': round(float(hi), 1), 'n': n,
            'avg_conf': round(float(max_conf[mask].mean()), 4) if n > 0 else None,
            'avg_acc':  round(float(is_correct[mask].mean()), 4) if n > 0 else None,
        })

    return {
        'acc_micro':      round(float(acc_micro),  4),
        'acc_macro':      round(acc_macro,          4),
        'f1_micro':       round(float(f1_micro),    4),
        'f1_macro':       round(float(f1_macro),    4),
        'sens_macro':     round(sens_macro,          4),
        'spec_macro':     round(spec_macro,          4),
        'mode':           round(mode,                4),   # 有序距离误差（越低越好）
        'top2_acc':       round(top2_acc,            4),   # Top-2 准确率
        'qwk':            round(qwk,                 4),   # 二次加权 Kappa
        'ece':            round(ece,                  4),   # 期望标定误差（越低越好）
        'ce_loss':        round(ce_loss,              4),   # CE loss（GT 标签；早停参考）
        'sens_per_class': [round(float(x), 4) for x in sens_per],
        'spec_per_class': [round(x, 4) for x in spec_per],
        # 原始预测（供 bootstrap CI 使用，不影响其他逻辑）
        'preds':  y_pred.tolist(),
        'labels': y_true.tolist(),
        '_probs_array': y_prob,   # numpy (N,C), popped before json dump, saved as probs.npy

        'confusion_matrix': cm.tolist(),
        'calibration_bins': calib_bins,                   # 可靠性图原始数据
    }


# ── 各方法训练步骤 ────────────────────────────────────────────────

def train_epoch_rc_cc(backbone, classifier, loader, optimizer, device, method='rc'):
    from methods.rc_cc import RCLoss, CCLoss
    criterion = RCLoss() if method == 'rc' else CCLoss()
    backbone.train(); classifier.train()
    total_loss = 0.

    for imgs, labels, partial, _ in tqdm(loader, desc=method, leave=False):
        imgs, partial = imgs.to(device), partial.float().to(device)
        optimizer.zero_grad()
        logits = classifier(backbone(imgs))
        loss   = criterion(logits, partial)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_proden(backbone, classifier, loader, optimizer, device, proden_loss):
    backbone.train(); classifier.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc='proden', leave=False):
        imgs, indices = imgs.to(device), indices.to(device)
        optimizer.zero_grad()
        logits = classifier(backbone(imgs))
        loss   = proden_loss(logits, indices)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            proden_loss.update(logits.detach(), indices)
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_able(backbone, classifier, loader, optimizer, device,
                     able_loss, momentum_backbone, momentum_classifier):
    backbone.train(); classifier.train()
    total_loss = 0.
    momentum = 0.999

    for imgs, labels, partial, indices in tqdm(loader, desc='able', leave=False):
        imgs, partial_d, indices = imgs.to(device), partial.float().to(device), indices.to(device)

        # query 特征（student）
        feat_q = backbone(imgs)
        logits = classifier(feat_q)

        # key 特征（momentum encoder）
        with torch.no_grad():
            feat_k  = momentum_backbone(imgs)
            k_norm  = F.normalize(feat_k, dim=1)

        q_norm = F.normalize(feat_q, dim=1)

        # 对比损失 + 消歧损失
        loss_con = able_loss.contrastive_loss(q_norm, k_norm, partial_d)
        loss_dis = able_loss.disambiguation_loss(logits, indices)
        loss = loss_dis + loss_con

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 更新 momentum encoder
        with torch.no_grad():
            for q_p, k_p in zip(backbone.parameters(), momentum_backbone.parameters()):
                k_p.data = momentum * k_p.data + (1 - momentum) * q_p.data
            for q_p, k_p in zip(classifier.parameters(), momentum_classifier.parameters()):
                k_p.data = momentum * k_p.data + (1 - momentum) * q_p.data

        able_loss.enqueue(k_norm.detach())
        able_loss.update_weights(logits.detach(), indices)
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_dirk(backbone, classifier, loader, optimizer, device, dirk_loss):
    backbone.train(); classifier.train()
    total_loss = 0.

    for imgs, labels, partial, _ in tqdm(loader, desc='dirk', leave=False):
        imgs, partial_d = imgs.to(device), partial.float().to(device)

        # teacher 推理（no grad）
        teacher_logits = dirk_loss.get_teacher_logits(imgs)

        # student 前向 + loss
        optimizer.zero_grad()
        student_logits = classifier(backbone(imgs))
        loss = dirk_loss(student_logits, teacher_logits, partial_d)
        loss.backward()
        optimizer.step()

        # 每个 batch 后 EMA 更新 teacher
        dirk_loss.update_teacher(backbone, classifier)
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_cad(cad_model, loader, optimizer, device):
    cad_model.train()
    total_loss = 0.

    for imgs, labels, partial, _ in tqdm(loader, desc='cad', leave=False):
        imgs, partial_d = imgs.to(device), partial.float().to(device)
        optimizer.zero_grad()
        loss = cad_model.compute_loss(imgs, partial_d)
        loss.backward()
        optimizer.step()
        cad_model.update_momentum()
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_lws(backbone, classifier, loader, optimizer, device, lws_loss):
    backbone.train(); classifier.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc='lws', leave=False):
        imgs, indices = imgs.to(device), indices.to(device)
        optimizer.zero_grad()
        logits = classifier(backbone(imgs))
        loss   = lws_loss(logits, indices)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            lws_loss.update(logits.detach(), indices)
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_cavl(backbone, classifier, loader, optimizer, device, cavl_loss):
    backbone.train(); classifier.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc='cavl', leave=False):
        imgs, partial_d = imgs.to(device), partial.float().to(device)
        indices = indices.to(device)
        optimizer.zero_grad()
        logits = classifier(backbone(imgs))
        loss   = cavl_loss(logits, indices)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            cavl_loss.update(logits.detach(), partial_d, indices)
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_pico(pico_model, loader, optimizer, device, epoch):
    pico_model.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc='pico', leave=False):
        imgs    = imgs.to(device)
        indices = indices.to(device)
        optimizer.zero_grad()
        loss = pico_model.compute_loss(imgs, partial.float().to(device), indices, epoch)
        loss.backward()
        optimizer.step()
        pico_model.update_momentum()
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_pop(backbone, classifier, loader, optimizer, device, pop_loss, epoch,
                     aux_lambda: float = 0.0):
    backbone.train(); classifier.train()
    total_loss = 0.

    has_aux = hasattr(pop_loss, 'aux_loss') and aux_lambda > 0
    for imgs, labels, partial, indices in tqdm(loader, desc='pop', leave=False):
        imgs, indices = imgs.to(device), indices.to(device)
        optimizer.zero_grad()
        logits = classifier(backbone(imgs))
        loss = pop_loss(logits, indices)
        if has_aux:
            loss = loss + aux_lambda * pop_loss.aux_loss()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            pop_loss.update(logits.detach(), indices)
        total_loss += loss.item()

    pop_loss.end_of_epoch(epoch)
    return total_loss / len(loader)


def train_epoch_idgp(backbone, classifier, loader, optimizer, device, idgp_loss, epoch):
    backbone.train(); classifier.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc='idgp', leave=False):
        imgs, indices = imgs.to(device), indices.to(device)
        optimizer.zero_grad()
        feat   = backbone(imgs)
        logits = classifier(feat)
        loss   = idgp_loss(feat, logits, indices, epoch)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            idgp_loss.update(feat.detach(), logits.detach(), indices)
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_cel(cel_model, loader, optimizer, device, epoch):
    cel_model.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc='cel', leave=False):
        # 两个视图用同一 batch 的随机增强（train transform 含随机翻转/色彩抖动）
        imgs_w  = imgs.to(device)
        # 第二个视图：再次前向（利用 train transform 的随机性）
        imgs_s  = imgs.to(device)   # 同一张图，transform 已在 DataLoader 中应用
        partial_d = partial.float().to(device)
        indices   = indices.to(device)
        optimizer.zero_grad()
        loss = cel_model.compute_loss(imgs_w, imgs_s, partial_d, indices, epoch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_valen(valen_model, loader, optimizer, device, epoch):
    valen_model.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc='valen', leave=False):
        imgs      = imgs.to(device)
        partial_d = partial.float().to(device)
        indices   = indices.to(device)
        optimizer.zero_grad()
        loss = valen_model.compute_loss(imgs, partial_d, indices, epoch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_oapll(backbone, classifier, loader, optimizer, device, oapll_loss, epoch):
    backbone.train(); classifier.train()
    total_loss = 0.
    params = list(backbone.parameters()) + list(classifier.parameters())
    use_proto = hasattr(oapll_loss, 'update_prototypes')

    for imgs, labels, partial, indices in tqdm(loader, desc='oapll', leave=False):
        imgs, indices = imgs.to(device), indices.to(device)
        optimizer.zero_grad()
        feat   = backbone(imgs)
        logits = classifier(feat)
        loss   = oapll_loss(logits, indices, epoch=epoch)
        loss.backward()
        nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        with torch.no_grad():
            oapll_loss.update(logits.detach(), indices)
            if use_proto:
                oapll_loss.update_prototypes(feat.detach(), indices)
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_oapll_feat(backbone, classifier, loader, optimizer, device, oapll_loss, epoch):
    """与 train_epoch_oapll 相同，但把 features 和 classifier 传给 loss.forward/update。
    用于 oapll_contra, oapll_mixup, oapll_dual 等需要特征的变体。"""
    backbone.train(); classifier.train()
    total_loss = 0.
    params = list(backbone.parameters()) + list(classifier.parameters())
    if hasattr(oapll_loss, 'g_head'):
        params += list(oapll_loss.g_head.parameters())

    for imgs, labels, partial, indices in tqdm(loader, desc='oapll', leave=False):
        imgs, indices = imgs.to(device), indices.to(device)
        optimizer.zero_grad()
        feat   = backbone(imgs)
        logits = classifier(feat)
        loss   = oapll_loss(logits, indices, epoch=epoch,
                            features=feat, classifier=classifier)
        loss.backward()
        nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        with torch.no_grad():
            import inspect
            if 'features' in inspect.signature(oapll_loss.update).parameters:
                oapll_loss.update(logits.detach(), indices, features=feat.detach())
            else:
                oapll_loss.update(logits.detach(), indices)
        total_loss += loss.item()

    return total_loss / len(loader)


# ── LNL / LFC 训练函数 ──────────────────────────────────────────

def train_epoch_lnl_simple(backbone, classifier, loader, optimizer, device,
                           lnl_loss, noisy_labels, method_name='lnl_sce'):
    """Training epoch for SCE / ELR (loss-only LNL methods)."""
    backbone.train(); classifier.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc=method_name, leave=False):
        imgs, indices = imgs.to(device), indices.to(device)
        noisy = noisy_labels[indices]

        optimizer.zero_grad()
        logits = classifier(backbone(imgs))

        if method_name == 'lnl_elr':
            loss = lnl_loss(logits, noisy, indices)
        else:
            loss = lnl_loss(logits, noisy)

        loss.backward()
        optimizer.step()

        if method_name == 'lnl_elr' and hasattr(lnl_loss, 'update_target'):
            with torch.no_grad():
                lnl_loss.update_target(logits.detach(), indices)

        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_coteaching(backbone, classifier, loader, optimizer, device,
                           coteaching_loss, noisy_labels, epoch):
    """Training epoch for Co-teaching (shared backbone + two classifier heads)."""
    backbone.train(); classifier.train(); coteaching_loss.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc='coteaching', leave=False):
        imgs, indices = imgs.to(device), indices.to(device)
        noisy = noisy_labels[indices]

        optimizer.zero_grad()
        features = backbone(imgs)
        logits1 = classifier(features)
        loss1, loss2 = coteaching_loss(features, logits1, noisy, epoch)

        loss = loss1 + loss2
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_lfc_simple(backbone, classifier, loader, optimizer, device,
                           lfc_loss, crowd_labels, method_name='lfc_mv'):
    """Training epoch for MV / DS (pre-aggregated label, loss-only)."""
    backbone.train(); classifier.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc=method_name, leave=False):
        imgs, indices = imgs.to(device), indices.to(device)

        optimizer.zero_grad()
        logits = classifier(backbone(imgs))
        loss = lfc_loss(logits, indices)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_lfc_crowd(backbone, classifier, loader, optimizer, device,
                          lfc_loss, crowd_labels, method_name='lfc_crowdlayer',
                          feat_dim=None):
    """Training epoch for CrowdLayer / CoNAL / TraceReg (need per-annotator labels)."""
    backbone.train(); classifier.train(); lfc_loss.train()
    total_loss = 0.

    for imgs, labels, partial, indices in tqdm(loader, desc=method_name, leave=False):
        imgs, indices = imgs.to(device), indices.to(device)
        crowd = crowd_labels[indices]  # (B, K)

        optimizer.zero_grad()
        features = backbone(imgs)
        logits = classifier(features)

        if method_name == 'lfc_conal':
            loss = lfc_loss(features.detach(), logits, crowd)
        else:
            loss = lfc_loss(logits, crowd)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# ── 主函数 ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', default='rc',
                        choices=['rc', 'cc', 'proden', 'able', 'dirk', 'cad',
                                 'lws', 'cavl', 'pico', 'pop', 'idgp', 'cel', 'valen',
                                 'oapll', 'oapll_proto', 'oapll_adaptive',
                                 'oapll_fast', 'oapll_purify', 'oapll_contra',
                                 'oapll_mixup', 'oapll_curriculum', 'oapll_sym',
                                 'oapll_dual', 'oapll_dirichlet', 'oapll_rank',
                                 'oapll_ensemble',
                                 'pop_ord', 'valen_ord', 'idgp_ord',
                                 'pop_ord_c1', 'pop_ord_c2', 'pop_adaord', 'pop_ucor', 'valen_ucor', 'idgp_ucor',
                                 # LNL baselines
                                 'lnl_sce', 'lnl_coteaching', 'lnl_elr',
                                 # LFC baselines
                                 'lfc_mv', 'lfc_ds', 'lfc_crowdlayer',
                                 'lfc_conal', 'lfc_tracereg'])
    parser.add_argument('--sigma',      type=float, default=1.0,
                        help='OA-PLL: ordinal kernel bandwidth σ')
    parser.add_argument('--lambda_ord', type=float, default=1.0,
                        help='OA-PLL: weight for ordinal regularization loss')
    parser.add_argument('--warmup_ord', type=int,   default=5,
                        help='OA-PLL: epochs before L_ord kicks in (linearly ramped up)')
    parser.add_argument('--proto_kernel', action='store_true',
                        help='OA-PLL v2: use feature-space prototype distances for ordinal kernel')
    parser.add_argument('--warmup_proto', type=int, default=10,
                        help='oapll_proto: 开始引入 feature-space K 前的热身 epoch 数')
    parser.add_argument('--blend_epochs', type=int, default=20,
                        help='oapll_proto: K_label → K_proto 软融合所需 epoch 数（默认20）')
    parser.add_argument('--beta', type=float, default=0.0,
                        help='自适应核宽强度 β：β=0 为固定核，β>0 启用实例自适应')
    # ── 新 OA-PLL 变体参数 ──
    parser.add_argument('--lambda_con',    type=float, default=0.5,  help='oapll_contra: 对比损失权重')
    parser.add_argument('--tau_con',       type=float, default=0.1,  help='oapll_contra: 温度')
    parser.add_argument('--lambda_mix',    type=float, default=1.0,  help='oapll_mixup: mixup 损失权重')
    parser.add_argument('--mix_alpha',     type=float, default=0.4,  help='oapll_mixup: Beta 分布参数')
    parser.add_argument('--lambda_sym',    type=float, default=0.5,  help='oapll_sym/ensemble: 对称损失权重')
    parser.add_argument('--lambda_rank',   type=float, default=0.5,  help='oapll_rank: 排名损失权重')
    parser.add_argument('--rank_margin',   type=float, default=0.1,  help='oapll_rank: margin')
    parser.add_argument('--lambda_g',      type=float, default=0.5,  help='oapll_dual: g_head 损失权重')
    parser.add_argument('--prior_strength', type=float, default=2.0, help='oapll_dirichlet: 先验强度')
    parser.add_argument('--lr_alpha',      type=float, default=0.1,  help='oapll_dirichlet: 证据积累率')
    parser.add_argument('--alpha_purify',  type=float, default=0.5,  help='oapll_purify/ensemble: 序数净化权重')
    parser.add_argument('--dataset', default='messidor2',
                        choices=['messidor2', 'papila', 'glaucoma_fundus', 'aptos2019', 'mmac', 'drtid', 'acne04', 'covidgr', 'kneeoa', 'sicapv2', 'breastidc'],
                        help='数据集选择')
    parser.add_argument('--backbone', default='retfound',
                        choices=['retfound', 'panderm', 'resnet18', 'resnet50', 'raddino', 'uni'])
    parser.add_argument('--retfound_path', default='checkpoints/retfound')
    parser.add_argument('--retfound_ckpt', default='checkpoints/retfound/RETFound_dinov2_meh.pth')
    # 数据集路径
    parser.add_argument('--messidor2_dir',      default='datasets/MESSIDOR2')
    parser.add_argument('--papila_dir',         default='datasets/PAPILA')
    parser.add_argument('--glaucoma_fundus_dir',default='datasets/Glaucoma_fundus')
    parser.add_argument('--aptos2019_dir',      default='datasets/APTOS2019')
    parser.add_argument('--mmac_dir',           default='datasets/MMAC')
    parser.add_argument('--drtid_dir',          default='datasets/DRTiD')
    parser.add_argument('--acne04_dir',         default='datasets/ACNE04')
    parser.add_argument('--covidgr_dir',        default='datasets/COVIDGR')
    parser.add_argument('--kneeoa_dir',         default='datasets/KneeOA')
    parser.add_argument('--sicapv2_dir',        default='datasets/SICAPv2')
    parser.add_argument('--breastidc_dir',      default='datasets/BreastIDC')
    parser.add_argument('--panderm_ckpt',       default='checkpoints/panderm/panderm_bb_data6_checkpoint-499.pth')
    parser.add_argument('--raddino_ckpt',       default='checkpoints/raddino/raddino_vitb14.pth')
    parser.add_argument('--uni_ckpt',            default='checkpoints/uni/pytorch_model.bin')
    parser.add_argument('--partial_labels', default=None,
                        help='候选标签 npy 路径，默认自动推导')
    parser.add_argument('--output_dir', default=None,
                        help='结果输出目录，默认自动推导为 outputs/{dataset}/{backbone}/results')
    parser.add_argument('--epochs',     type=int,   default=100)
    parser.add_argument('--batch_size', type=int,   default=32)
    parser.add_argument('--lr',         type=float, default=1e-5)
    parser.add_argument('--lr_head',    type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--warmup_epochs', type=int, default=10,
                        help='DIRK/CAD warmup epochs，先用 RC loss 热身')
    parser.add_argument('--patience',      type=int, default=10)
    parser.add_argument('--smooth_window', type=int, default=1,
                        help='Early stopping: 用最近 k 个 epoch 指标均值做 patience 判断，'
                             'k=1 为标准单 epoch 比较（默认）')
    parser.add_argument('--es_metric',     default='macro_acc',
                        choices=['macro_acc', 'ce_loss'],
                        help='Early stopping / checkpoint 保存指标：'
                             'macro_acc=val 宏平均准确率（越高越好，默认）；'
                             'ce_loss=val CE loss（越低越好）')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--gpu',         type=int, default=0,
                        help='使用的 GPU 编号，多卡并行时指定不同卡（默认 0）')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--ucor_aux_lambda', type=float, default=0.1,
                        help='UCOR: weight for kernel-consistency aux loss (default 0.1)')
    parser.add_argument('--ucor_kernel_lr', type=float, default=1e-2,
                        help='UCOR: LR for learnable kernel params (default 1e-2)')
    parser.add_argument('--test_only', type=str, default=None,
                        help='If set, path to existing run_dir; skip training, load best.pth, eval+save')
    # ── LNL / LFC 参数 ──
    parser.add_argument('--noise_rate',   type=float, default=0.3,
                        help='Co-teaching: estimated noise rate')
    parser.add_argument('--n_annotators', type=int,   default=5,
                        help='LFC: number of simulated annotators')
    parser.add_argument('--lam_trace',    type=float, default=0.01,
                        help='TraceReg: trace regularization weight')
    parser.add_argument('--elr_lambda',   type=float, default=3.0,
                        help='ELR: regularization weight')
    parser.add_argument('--elr_beta',     type=float, default=0.7,
                        help='ELR: target EMA momentum')
    args = parser.parse_args()

    # 自动推导路径
    base_dir = f'outputs/{args.dataset}/{args.backbone}'
    if args.output_dir is None:
        args.output_dir = f'{base_dir}/results'
    if args.partial_labels is None:
        args.partial_labels = f'{base_dir}/features/partial_labels_model_tau0.3.npy'

    # 每次运行建一个独立子目录
    run_name = f'{args.method}_{args.backbone}_seed{args.seed}_{datetime.now().strftime("%m%d_%H%M%S")}'
    run_dir  = os.path.join(args.output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    img_size = 518 if args.backbone == 'raddino' else 224
    print(f'Dataset: {args.dataset} | Method: {args.method} | Backbone: {args.backbone} | Seed: {args.seed} | Device: {device} | img_size: {img_size}')
    print(f'Run dir: {run_dir}')

    # ── 方法类别 ──
    LNL_METHODS = {'lnl_sce', 'lnl_coteaching', 'lnl_elr'}
    LFC_METHODS = {'lfc_mv', 'lfc_ds', 'lfc_crowdlayer', 'lfc_conal', 'lfc_tracereg'}

    # 全量候选标签（train split 用，与 dataset 的 split 索引对齐）
    partial_labels_all = torch.from_numpy(
        np.load(args.partial_labels)
    ).long()

    num_classes = {'messidor2': 5, 'papila': 3, 'glaucoma_fundus': 3, 'aptos2019': 5, 'mmac': 5, 'drtid': 5, 'acne04': 4, 'covidgr': 5, 'kneeoa': 5, 'sicapv2': 4, 'breastidc': 3}[args.dataset]

    # 数据集（固定预分 train/val/test 文件夹）
    tf_train = get_transforms('train', img_size)
    tf_val   = get_transforms('val',   img_size)
    if args.dataset == 'messidor2':
        root = args.messidor2_dir
        train_ds = get_messidor2_dataset(root, 'train', tf_train, partial_labels_all.numpy())
        val_ds   = get_messidor2_dataset(root, 'val',   tf_val)
        test_ds  = get_messidor2_dataset(root, 'test',  tf_val)
    elif args.dataset == 'papila':
        root = args.papila_dir
        train_ds = get_papila_dataset(root, 'train', tf_train, partial_labels_all.numpy())
        val_ds   = get_papila_dataset(root, 'val',   tf_val)
        test_ds  = get_papila_dataset(root, 'test',  tf_val)
    elif args.dataset == 'glaucoma_fundus':
        root = args.glaucoma_fundus_dir
        train_ds = get_glaucoma_fundus_dataset(root, 'train', tf_train, partial_labels_all.numpy())
        val_ds   = get_glaucoma_fundus_dataset(root, 'val',   tf_val)
        test_ds  = get_glaucoma_fundus_dataset(root, 'test',  tf_val)
    elif args.dataset == 'aptos2019':
        root = args.aptos2019_dir
        train_ds = get_aptos2019_dataset(root, 'train', tf_train, partial_labels_all.numpy())
        val_ds   = get_aptos2019_dataset(root, 'val',   tf_val)
        test_ds  = get_aptos2019_dataset(root, 'test',  tf_val)
    elif args.dataset == 'mmac':
        root = args.mmac_dir
        train_ds = get_mmac_dataset(root, 'train', tf_train, partial_labels_all.numpy())
        val_ds   = get_mmac_dataset(root, 'val',   tf_val)
        test_ds  = get_mmac_dataset(root, 'test',  tf_val)
    elif args.dataset == 'drtid':
        root = args.drtid_dir
        train_ds = get_drtid_dataset(root, 'train', tf_train, partial_labels_all.numpy())
        val_ds   = get_drtid_dataset(root, 'val',   tf_val)
        test_ds  = get_drtid_dataset(root, 'test',  tf_val)
    elif args.dataset == 'acne04':
        root = args.acne04_dir
        train_ds = get_acne04_dataset(root, 'train', transform=tf_train, partial_labels=partial_labels_all.numpy())
        val_ds   = get_acne04_dataset(root, 'val',   transform=tf_val)
        test_ds  = get_acne04_dataset(root, 'test',  transform=tf_val)
    elif args.dataset == 'covidgr':
        root = args.covidgr_dir
        train_ds = get_covidgr_dataset(root, 'train', tf_train, partial_labels_all.numpy())
        val_ds   = get_covidgr_dataset(root, 'val',   tf_val)
        test_ds  = get_covidgr_dataset(root, 'test',  tf_val)
    elif args.dataset == 'kneeoa':
        root = args.kneeoa_dir
        train_ds = get_kneeoa_dataset(root, 'train', tf_train, partial_labels_all.numpy())
        val_ds   = get_kneeoa_dataset(root, 'val',   tf_val)
        test_ds  = get_kneeoa_dataset(root, 'test',  tf_val)
    elif args.dataset == 'sicapv2':
        root = args.sicapv2_dir
        train_ds = get_sicapv2_dataset(root, 'train', tf_train, partial_labels_all.numpy())
        val_ds   = get_sicapv2_dataset(root, 'val',   tf_val)
        test_ds  = get_sicapv2_dataset(root, 'test',  tf_val)
    elif args.dataset == 'breastidc':
        root = args.breastidc_dir
        train_ds = get_breastidc_dataset(root, 'train', tf_train, partial_labels_all.numpy())
        val_ds   = get_breastidc_dataset(root, 'val',   tf_val)
        test_ds  = get_breastidc_dataset(root, 'test',  tf_val)
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')

    g = torch.Generator()
    g.manual_seed(args.seed)

    # Windows 下 spawn 多进程共享内存有限，自动降为 0
    import platform
    num_workers = 0 if platform.system() == 'Windows' else args.num_workers

    cad_batch_size = args.batch_size

    train_indexed = IndexedDataset(train_ds)
    train_loader = DataLoader(train_indexed, batch_size=cad_batch_size,
                              shuffle=True, num_workers=num_workers, pin_memory=True,
                              worker_init_fn=seed_worker, generator=g,
                              drop_last=True)
    val_loader  = DataLoader(val_ds,  batch_size=args.batch_size,
                             shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=num_workers, pin_memory=True)

    print(f'Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}')

    # ── 为 LNL / LFC 生成标注 ──
    noisy_labels_tensor = None
    crowd_labels_tensor = None
    if args.method in LNL_METHODS or args.method in LFC_METHODS:
        pl_np = train_ds.partial_labels  # (N, C) numpy
        rng = np.random.RandomState(args.seed)

        if args.method in LNL_METHODS:
            # 从候选集中随机抽取一个作为 noisy label
            N, C = pl_np.shape
            noisy = np.zeros(N, dtype=np.int64)
            for i in range(N):
                candidates = np.where(pl_np[i] > 0)[0]
                noisy[i] = rng.choice(candidates)
            noisy_labels_tensor = torch.from_numpy(noisy).long().to(device)
            n_wrong = (noisy != np.array([train_ds[i][1] for i in range(N)])).sum()
            print(f'LNL: generated noisy labels, noise rate = {n_wrong/N:.1%}')

        if args.method in LFC_METHODS:
            # 模拟 K 个标注者，各自从候选集独立采样
            N, C = pl_np.shape
            K = args.n_annotators
            crowd = np.zeros((N, K), dtype=np.int64)
            for i in range(N):
                candidates = np.where(pl_np[i] > 0)[0]
                for k in range(K):
                    crowd[i, k] = rng.choice(candidates)
            crowd_labels_tensor = torch.from_numpy(crowd).long().to(device)
            print(f'LFC: generated {K}-annotator labels from candidate sets')

    # 模型
    ckpt_map = {'panderm': args.panderm_ckpt, 'raddino': args.raddino_ckpt, 'uni': args.uni_ckpt}
    ckpt_path = ckpt_map.get(args.backbone, args.retfound_ckpt)
    backbone, classifier, feat_dim = build_model(
        args.backbone, None, num_classes,
        args.retfound_path, ckpt_path, device
    )

    # 优化器
    backbone_params  = list(backbone.parameters())
    classifier_params = list(classifier.parameters())
    optimizer = torch.optim.AdamW([
        {'params': backbone_params,   'lr': args.lr},
        {'params': classifier_params, 'lr': args.lr_head},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 方法特定初始化
    method_loss = None
    if args.method == 'proden':
        from methods.proden import PRODENLoss
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = PRODENLoss(len(train_ds), num_classes, pl_tensor)

    elif args.method == 'able':
        from methods.able import ABLELoss
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = ABLELoss(feat_dim, len(train_ds), num_classes, pl_tensor).to(device)
        momentum_backbone   = copy.deepcopy(backbone)
        momentum_classifier = copy.deepcopy(classifier)
        for p in list(momentum_backbone.parameters()) + list(momentum_classifier.parameters()):
            p.requires_grad_(False)

    elif args.method == 'dirk':
        from methods.dirk import DIRKLoss
        # 传入 backbone 和 classifier，在 DIRKLoss 内部分别 deepcopy 作为 teacher
        method_loss = DIRKLoss(backbone, classifier, num_classes).to(device)

    elif args.method == 'cad':
        from methods.cad import CAD
        cad_model = CAD(backbone, classifier, feat_dim, num_classes).to(device)
        optimizer = torch.optim.SGD(cad_model.parameters(),
                                    lr=args.lr, momentum=0.9,
                                    weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'lws':
        from methods.lws import LWSLoss
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = LWSLoss(len(train_ds), num_classes, pl_tensor)

    elif args.method == 'cavl':
        from methods.cavl import CAVLoss
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = CAVLoss(len(train_ds), num_classes, pl_tensor)

    elif args.method == 'pico':
        from methods.pico import PiCO
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        pico_model = PiCO(backbone, classifier, feat_dim, num_classes,
                          pl_tensor, warmup_epochs=args.warmup_epochs).to(device)
        optimizer = torch.optim.SGD(pico_model.parameters(),
                                    lr=args.lr, momentum=0.9,
                                    weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'pop':
        from methods.pop import POPLoss
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = POPLoss(len(train_ds), num_classes, pl_tensor,
                              warmup_epochs=args.warmup_epochs)

    elif args.method == 'pop_ord':
        from methods.pop_ord import POPOrdLoss
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = POPOrdLoss(len(train_ds), num_classes, pl_tensor,
                                 sigma=args.sigma,
                                 alpha_purify=args.alpha_purify,
                                 beta_adapt=args.beta,
                                 warmup_epochs=args.warmup_epochs).to(device)

    elif args.method == 'pop_ord_c1':
        from methods.pop_ord_ablation import POPOrdC1Loss
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = POPOrdC1Loss(len(train_ds), num_classes, pl_tensor,
                                   sigma=args.sigma,
                                   warmup_epochs=args.warmup_epochs).to(device)

    elif args.method == 'pop_ord_c2':
        from methods.pop_ord_ablation import POPOrdC2Loss
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = POPOrdC2Loss(len(train_ds), num_classes, pl_tensor,
                                   sigma=args.sigma,
                                   alpha_purify=args.alpha_purify,
                                   warmup_epochs=args.warmup_epochs).to(device)

    elif args.method == 'pop_adaord':
        from methods.pop_adaord import POPAdaOrdLoss
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = POPAdaOrdLoss(len(train_ds), num_classes, pl_tensor,
                                    sigma_base=args.sigma,
                                    alpha_purify=args.alpha_purify,
                                    beta_spread=args.beta,
                                    warmup_epochs=args.warmup_epochs).to(device)

    elif args.method == 'pop_ucor':
        from methods.pop_ucor import POPUCORLoss
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = POPUCORLoss(len(train_ds), num_classes, pl_tensor,
                                  init_sigma=args.sigma,
                                  alpha_purify=args.alpha_purify,
                                  warmup_epochs=args.warmup_epochs).to(device)
        optimizer.add_param_group({'params': list(method_loss.kernel_params()),
                                   'lr': args.ucor_kernel_lr, 'weight_decay': 0.0})

    elif args.method == 'idgp':
        from methods.idgp import IDGPLoss
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = IDGPLoss(feat_dim, len(train_ds), num_classes, pl_tensor,
                               lam_ramp=args.epochs // 2).to(device)
        # IDGP 的 g_head 需要加入优化器
        optimizer = torch.optim.AdamW([
            {'params': backbone_params,            'lr': args.lr},
            {'params': classifier_params,          'lr': args.lr_head},
            {'params': method_loss.g_head.parameters(), 'lr': args.lr_head},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'idgp_ord':
        from methods.idgp_ord import IDGPOrdLoss
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = IDGPOrdLoss(feat_dim, len(train_ds), num_classes, pl_tensor,
                                  sigma=args.sigma,
                                  beta_adapt=args.beta,
                                  lambda_rank=args.lambda_rank,
                                  lam_ramp=args.epochs // 2).to(device)
        optimizer = torch.optim.AdamW([
            {'params': backbone_params,            'lr': args.lr},
            {'params': classifier_params,          'lr': args.lr_head},
            {'params': method_loss.g_head.parameters(), 'lr': args.lr_head},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'idgp_ucor':
        from methods.idgp_ucor import IDGPUCORLoss
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = IDGPUCORLoss(feat_dim, len(train_ds), num_classes, pl_tensor,
                                   init_sigma=args.sigma,
                                   lambda_rank=args.lambda_rank,
                                   lam_ramp=args.epochs // 2).to(device)
        optimizer = torch.optim.AdamW([
            {'params': backbone_params,            'lr': args.lr},
            {'params': classifier_params,          'lr': args.lr_head},
            {'params': method_loss.g_head.parameters(), 'lr': args.lr_head},
            {'params': list(method_loss.kernel_params()),
             'lr': args.ucor_kernel_lr, 'weight_decay': 0.0},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'cel':
        from methods.cel import CEL
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        cel_model = CEL(backbone, classifier, feat_dim, num_classes,
                        pl_tensor, wp_epochs=args.warmup_epochs).to(device)
        optimizer = torch.optim.AdamW(cel_model.parameters(),
                                      lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'valen':
        from methods.valen import VALEN
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        valen_model = VALEN(backbone, classifier, feat_dim, num_classes,
                            pl_tensor, warmup_epochs=args.warmup_epochs).to(device)
        optimizer = torch.optim.AdamW(valen_model.parameters(),
                                      lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'valen_ord':
        from methods.valen_ord import VALENOrd
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        valen_model = VALENOrd(backbone, classifier, feat_dim, num_classes,
                               pl_tensor, sigma=args.sigma,
                               beta_adapt=args.beta,
                               warmup_epochs=args.warmup_epochs).to(device)
        optimizer = torch.optim.AdamW(valen_model.parameters(),
                                      lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'valen_ucor':
        from methods.valen_ucor import VALENUCOR
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        valen_model = VALENUCOR(backbone, classifier, feat_dim, num_classes,
                                pl_tensor, init_sigma=args.sigma,
                                warmup_epochs=args.warmup_epochs).to(device)
        optimizer = torch.optim.AdamW([
            {'params': [p for n,p in valen_model.named_parameters() if 'kernel' not in n],
             'lr': args.lr, 'weight_decay': args.weight_decay},
            {'params': list(valen_model.kernel_params()),
             'lr': args.ucor_kernel_lr, 'weight_decay': 0.0},
        ])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'oapll_adaptive':
        from methods.oapll import OAPLLLossAdaptive
        pl_tensor   = torch.from_numpy(train_ds.partial_labels).long().to(device)
        print(f'[oapll_adaptive] sigma={args.sigma}, beta={args.beta}')
        method_loss = OAPLLLossAdaptive(len(train_ds), num_classes, pl_tensor,
                                        sigma=args.sigma,
                                        lambda_ord=args.lambda_ord,
                                        warmup_ord=args.warmup_ord,
                                        beta=args.beta).to(device)

    elif args.method in ('oapll', 'oapll_proto'):
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        if args.method == 'oapll_proto' or args.proto_kernel:
            from methods.oapll import OAPLLLossV2
            print(f'[oapll_proto] warmup_proto={args.warmup_proto}, blend_epochs={args.blend_epochs}')
            method_loss = OAPLLLossV2(len(train_ds), num_classes, pl_tensor,
                                      feat_dim=feat_dim,
                                      sigma=args.sigma,
                                      lambda_ord=args.lambda_ord,
                                      warmup_ord=args.warmup_ord,
                                      warmup_proto=args.warmup_proto,
                                      blend_epochs=args.blend_epochs).to(device)
        else:
            from methods.oapll import OAPLLLoss
            method_loss = OAPLLLoss(len(train_ds), num_classes, pl_tensor,
                                    sigma=args.sigma,
                                    lambda_ord=args.lambda_ord,
                                    warmup_ord=args.warmup_ord).to(device)

    elif args.method == 'oapll_fast':
        from methods.oapll import OAPLLFast
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = OAPLLFast(len(train_ds), num_classes, pl_tensor,
                                sigma=args.sigma).to(device)

    elif args.method == 'oapll_purify':
        from methods.oapll import OAPLLPurify
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = OAPLLPurify(len(train_ds), num_classes, pl_tensor,
                                  sigma=args.sigma,
                                  warmup_purify=args.warmup_epochs,
                                  alpha_purify=args.alpha_purify).to(device)

    elif args.method == 'oapll_contra':
        from methods.oapll import OAPLLContra
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = OAPLLContra(len(train_ds), num_classes, pl_tensor,
                                  sigma=args.sigma,
                                  lambda_con=args.lambda_con,
                                  tau_con=args.tau_con).to(device)

    elif args.method == 'oapll_mixup':
        from methods.oapll import OAPLLMixup
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = OAPLLMixup(len(train_ds), num_classes, pl_tensor,
                                 sigma=args.sigma,
                                 lambda_mix=args.lambda_mix,
                                 mix_alpha=args.mix_alpha).to(device)

    elif args.method == 'oapll_curriculum':
        from methods.oapll import OAPLLCurriculum
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = OAPLLCurriculum(len(train_ds), num_classes, pl_tensor,
                                      sigma=args.sigma).to(device)

    elif args.method == 'oapll_sym':
        from methods.oapll import OAPLLSym
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = OAPLLSym(len(train_ds), num_classes, pl_tensor,
                               sigma=args.sigma,
                               lambda_sym=args.lambda_sym).to(device)

    elif args.method == 'oapll_dual':
        from methods.oapll import OAPLLDual
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = OAPLLDual(len(train_ds), num_classes, pl_tensor,
                                sigma=args.sigma,
                                feat_dim=feat_dim,
                                lambda_g=args.lambda_g).to(device)
        # g_head 需要加入优化器
        optimizer = torch.optim.AdamW([
            {'params': backbone_params,            'lr': args.lr},
            {'params': classifier_params,          'lr': args.lr_head},
            {'params': method_loss.g_head.parameters(), 'lr': args.lr_head},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'oapll_dirichlet':
        from methods.oapll import OAPLLDirichlet
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = OAPLLDirichlet(len(train_ds), num_classes, pl_tensor,
                                     sigma=args.sigma,
                                     prior_strength=args.prior_strength,
                                     lr_alpha=args.lr_alpha).to(device)

    elif args.method == 'oapll_rank':
        from methods.oapll import OAPLLRank
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = OAPLLRank(len(train_ds), num_classes, pl_tensor,
                                sigma=args.sigma,
                                lambda_rank=args.lambda_rank,
                                margin=args.rank_margin).to(device)

    elif args.method == 'oapll_ensemble':
        from methods.oapll import OAPLLEnsemble
        pl_tensor = torch.from_numpy(train_ds.partial_labels).long().to(device)
        method_loss = OAPLLEnsemble(len(train_ds), num_classes, pl_tensor,
                                    sigma=args.sigma,
                                    lambda_sym=args.lambda_sym,
                                    warmup_purify=args.warmup_epochs,
                                    alpha_purify=args.alpha_purify).to(device)

    # ── LNL 方法初始化 ──
    elif args.method == 'lnl_sce':
        from methods.lnl_sce import SCELoss
        method_loss = SCELoss(num_classes, alpha=1.0, beta=1.0).to(device)

    elif args.method == 'lnl_elr':
        from methods.lnl_elr import ELRLoss
        method_loss = ELRLoss(len(train_ds), num_classes,
                              lam=args.elr_lambda, beta=args.elr_beta).to(device)

    elif args.method == 'lnl_coteaching':
        from methods.lnl_coteaching import CoTeachingLoss
        method_loss = CoTeachingLoss(feat_dim, num_classes,
                                     noise_rate=args.noise_rate).to(device)
        # Co-teaching 的第二分类头需要加入优化器
        optimizer = torch.optim.AdamW([
            {'params': backbone.parameters(),              'lr': args.lr},
            {'params': classifier.parameters(),            'lr': args.lr_head},
            {'params': method_loss.classifier2.parameters(), 'lr': args.lr_head},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── LFC 方法初始化 ──
    elif args.method == 'lfc_mv':
        from methods.lfc_mv import MVLoss
        method_loss = MVLoss(len(train_ds), num_classes,
                             crowd_labels_tensor.to(device)).to(device)

    elif args.method == 'lfc_ds':
        from methods.lfc_ds import DSLoss
        method_loss = DSLoss(len(train_ds), num_classes,
                             crowd_labels_tensor).to(device)

    elif args.method == 'lfc_crowdlayer':
        from methods.lfc_crowdlayer import CrowdLayerLoss
        method_loss = CrowdLayerLoss(num_classes, args.n_annotators).to(device)
        # CrowdLayer 的标注者参数需要优化
        optimizer = torch.optim.AdamW([
            {'params': backbone.parameters(),           'lr': args.lr},
            {'params': classifier.parameters(),         'lr': args.lr_head},
            {'params': method_loss.parameters(),        'lr': args.lr_head},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'lfc_conal':
        from methods.lfc_conal import CoNALLoss
        method_loss = CoNALLoss(num_classes, args.n_annotators, feat_dim).to(device)
        optimizer = torch.optim.AdamW([
            {'params': backbone.parameters(),           'lr': args.lr},
            {'params': classifier.parameters(),         'lr': args.lr_head},
            {'params': method_loss.parameters(),        'lr': args.lr_head},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.method == 'lfc_tracereg':
        from methods.lfc_tracereg import TraceRegLoss
        method_loss = TraceRegLoss(num_classes, args.n_annotators,
                                   lam_trace=args.lam_trace).to(device)
        optimizer = torch.optim.AdamW([
            {'params': backbone.parameters(),           'lr': args.lr},
            {'params': classifier.parameters(),         'lr': args.lr_head},
            {'params': method_loss.parameters(),        'lr': args.lr_head},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 训练循环
    # es_metric 决定用什么信号监控早停：
    #   macro_acc → 越高越好（higher_better=True）
    #   ce_loss   → 越低越好（higher_better=False），对小不均衡数据集更稳定
    _es_higher_better = (args.es_metric == 'macro_acc')
    _es_best          = -np.inf if _es_higher_better else np.inf

    best_val_acc      = 0.          # 始终记录最佳 checkpoint 时的原始 val_macro（用于日志）
    best_val_metrics  = {}
    no_improve        = 0
    val_history: list = []          # 滑动窗口缓存
    best_ckpt         = os.path.join(run_dir, 'best.pth')

    # TEST-ONLY mode: skip training entirely. The post-training test block below
    # will load best.pth from the run_dir we override to.
    if args.test_only is not None:
        print(f'[TEST-ONLY] using checkpoint in {args.test_only}')
        run_dir = args.test_only
        best_ckpt = os.path.join(args.test_only, 'best.pth')
        args.epochs = 0  # skip training loop

    for epoch in range(1, args.epochs + 1):
        if args.method in ('rc', 'cc'):
            loss = train_epoch_rc_cc(backbone, classifier, train_loader,
                                     optimizer, device, method=args.method)
        elif args.method == 'proden':
            loss = train_epoch_proden(backbone, classifier, train_loader,
                                      optimizer, device, method_loss)
        elif args.method == 'able':
            loss = train_epoch_able(backbone, classifier, train_loader,
                                    optimizer, device, method_loss,
                                    momentum_backbone, momentum_classifier)
        elif args.method == 'dirk':
            loss = train_epoch_dirk(backbone, classifier, train_loader,
                                    optimizer, device, method_loss)
        elif args.method == 'cad':
            loss = train_epoch_cad(cad_model, train_loader, optimizer, device)
        elif args.method == 'lws':
            loss = train_epoch_lws(backbone, classifier, train_loader,
                                   optimizer, device, method_loss)
        elif args.method == 'cavl':
            loss = train_epoch_cavl(backbone, classifier, train_loader,
                                    optimizer, device, method_loss)
        elif args.method == 'pico':
            loss = train_epoch_pico(pico_model, train_loader, optimizer, device, epoch)
        elif args.method in ('pop', 'pop_ord', 'pop_ord_c1', 'pop_ord_c2', 'pop_adaord', 'pop_ucor'):
            aux_l = args.ucor_aux_lambda if args.method == 'pop_ucor' else 0.0
            loss = train_epoch_pop(backbone, classifier, train_loader,
                                   optimizer, device, method_loss, epoch, aux_lambda=aux_l)
        elif args.method in ('idgp', 'idgp_ord', 'idgp_ucor'):
            loss = train_epoch_idgp(backbone, classifier, train_loader,
                                    optimizer, device, method_loss, epoch)
        elif args.method == 'cel':
            loss = train_epoch_cel(cel_model, train_loader, optimizer, device, epoch)
        elif args.method in ('valen', 'valen_ord', 'valen_ucor'):
            loss = train_epoch_valen(valen_model, train_loader, optimizer, device, epoch)
        elif args.method in ('oapll', 'oapll_proto', 'oapll_adaptive',
                              'oapll_fast', 'oapll_purify', 'oapll_curriculum',
                              'oapll_sym', 'oapll_dirichlet', 'oapll_rank',
                              'oapll_ensemble'):
            loss = train_epoch_oapll(backbone, classifier, train_loader,
                                     optimizer, device, method_loss, epoch)
        elif args.method in ('oapll_contra', 'oapll_mixup', 'oapll_dual'):
            loss = train_epoch_oapll_feat(backbone, classifier, train_loader,
                                          optimizer, device, method_loss, epoch)

        # ── LNL methods ──
        elif args.method in ('lnl_sce', 'lnl_elr'):
            loss = train_epoch_lnl_simple(backbone, classifier, train_loader,
                                          optimizer, device, method_loss,
                                          noisy_labels_tensor, args.method)
        elif args.method == 'lnl_coteaching':
            loss = train_epoch_coteaching(backbone, classifier, train_loader,
                                          optimizer, device, method_loss,
                                          noisy_labels_tensor, epoch)

        # ── LFC methods ──
        elif args.method in ('lfc_mv', 'lfc_ds'):
            loss = train_epoch_lfc_simple(backbone, classifier, train_loader,
                                          optimizer, device, method_loss,
                                          crowd_labels_tensor, args.method)
        elif args.method in ('lfc_crowdlayer', 'lfc_conal', 'lfc_tracereg'):
            loss = train_epoch_lfc_crowd(backbone, classifier, train_loader,
                                         optimizer, device, method_loss,
                                         crowd_labels_tensor, args.method)

        scheduler.step()

        # OA-PLL: epoch 末钩子（update_kernel / end_of_epoch）
        if 'method_loss' in locals() and method_loss is not None:
            if hasattr(method_loss, 'update_kernel'):
                method_loss.update_kernel(epoch)
            if hasattr(method_loss, 'end_of_epoch'):
                method_loss.end_of_epoch(epoch)

        # 评估
        if args.method == 'cad':
            val_m = evaluate(cad_model.backbone, cad_model.classifier, val_loader, device)
        elif args.method == 'pico':
            val_m = evaluate(pico_model.backbone, pico_model.classifier, val_loader, device)
        elif args.method == 'cel':
            val_m = evaluate(cel_model.backbone, cel_model.classifier, val_loader, device)
        elif args.method in ('valen', 'valen_ord', 'valen_ucor'):
            val_m = evaluate(valen_model.backbone, valen_model.classifier, val_loader, device)
        else:
            val_m = evaluate(backbone, classifier, val_loader, device)

        # ── Early stopping：滑动窗口均值 + 可选指标 ─────────────────
        val_acc = val_m['acc_macro']

        # 取当前 epoch 的监控值（macro_acc 越高越好；ce_loss 越低越好）
        _es_raw = (val_m['acc_macro'] if args.es_metric == 'macro_acc'
                   else val_m['ce_loss'])
        val_history.append(_es_raw)
        smoothed_val = float(np.mean(val_history[-args.smooth_window:]))

        # 判断是否改善
        _improved = (smoothed_val > _es_best) if _es_higher_better \
                    else (smoothed_val < _es_best)

        flag = ''
        if _improved:
            _es_best         = smoothed_val
            best_val_acc     = val_acc          # 始终记录该 epoch 的原始 val_macro
            best_val_metrics = val_m
            no_improve       = 0
            if args.method == 'cad':
                torch.save(cad_model.state_dict(), best_ckpt)
            elif args.method == 'pico':
                torch.save(pico_model.state_dict(), best_ckpt)
            elif args.method == 'cel':
                torch.save(cel_model.state_dict(), best_ckpt)
            elif args.method in ('valen', 'valen_ord', 'valen_ucor'):
                torch.save(valen_model.state_dict(), best_ckpt)
            else:
                torch.save({'backbone': backbone.state_dict(),
                            'classifier': classifier.state_dict()}, best_ckpt)
            flag = ' ← best'
        else:
            no_improve += 1

        _es_tag = (f'{args.es_metric}={_es_raw:.4f}'
                   + (f'(s={smoothed_val:.4f})' if args.smooth_window > 1 else ''))
        print(f'Epoch {epoch:3d} | loss={loss:.4f} | '
              f'val macro={val_acc:.4f} ce={val_m["ce_loss"]:.4f} [{_es_tag}] '
              f'micro={val_m["acc_micro"]:.4f} '
              f'f1={val_m["f1_macro"]:.4f}{flag} [no improve: {no_improve}/{args.patience}]')

        if no_improve >= args.patience:
            print(f'\nEarly stopping at epoch {epoch}')
            break

    # 测试集评估（加载 best checkpoint）
    if args.method == 'cad':
        cad_model.load_state_dict(torch.load(best_ckpt))
        test_m = evaluate(cad_model.backbone, cad_model.classifier, test_loader, device)
    elif args.method == 'pico':
        pico_model.load_state_dict(torch.load(best_ckpt))
        test_m = evaluate(pico_model.backbone, pico_model.classifier, test_loader, device)
    elif args.method == 'cel':
        cel_model.load_state_dict(torch.load(best_ckpt))
        test_m = evaluate(cel_model.backbone, cel_model.classifier, test_loader, device)
    elif args.method in ('valen', 'valen_ord', 'valen_ucor'):
        valen_model.load_state_dict(torch.load(best_ckpt))
        test_m = evaluate(valen_model.backbone, valen_model.classifier, test_loader, device)
    else:
        ckpt = torch.load(best_ckpt)
        backbone.load_state_dict(ckpt['backbone'])
        classifier.load_state_dict(ckpt['classifier'])
        test_m = evaluate(backbone, classifier, test_loader, device)

    print(f'\n{"="*50}')
    print(f'Method:   {args.method} | Backbone: {args.backbone}')
    print(f'Val   macro acc={best_val_metrics.get("acc_macro",0):.4f}  micro acc={best_val_metrics.get("acc_micro",0):.4f}')
    print(f'Test  macro acc={test_m["acc_macro"]:.4f}  micro acc={test_m["acc_micro"]:.4f}')
    print(f'      f1 macro={test_m["f1_macro"]:.4f}  f1 micro={test_m["f1_micro"]:.4f}')
    print(f'      sens macro={test_m["sens_macro"]:.4f}  spec macro={test_m["spec_macro"]:.4f}')
    print(f'      sens per class={test_m["sens_per_class"]}')
    print(f'      spec per class={test_m["spec_per_class"]}')
    print(f'{"="*50}')

    # 保存结果：每个 run 一个 json，另外汇总追加到全局 results.txt
    result = {
        'method':       args.method,
        'dataset':      args.dataset,
        'backbone':     args.backbone,
        'seed':         args.seed,
        'hyperparams': {
            'sigma':         args.sigma,
            'beta':          args.beta,
            'alpha_purify':  args.alpha_purify,
            'lambda_rank':   args.lambda_rank,
            'warmup_epochs': args.warmup_epochs,
            'ucor_aux_lambda': args.ucor_aux_lambda,
            'ucor_kernel_lr': args.ucor_kernel_lr,
        },
        # val metrics (best checkpoint)
        'best_val_acc':      best_val_metrics.get('acc_macro', best_val_acc),
        'val_metrics':       best_val_metrics,
        # test metrics
        'test_acc':          test_m['acc_macro'],
        'test_metrics':      test_m,
        'run_dir':      run_dir,
        'timestamp':    datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    # Save probs as numpy for bootstrap CI (ECE, calibration analyses)
    probs_arr = result.get('test_metrics', {}).pop('_probs_array', None)
    if probs_arr is not None:
        np.save(os.path.join(run_dir, 'probs.npy'), probs_arr)
    # also strip _probs_array from val_metrics if present (not saved, but breaks json)
    if 'val_metrics' in result and isinstance(result['val_metrics'], dict):
        result['val_metrics'].pop('_probs_array', None)
    with open(os.path.join(run_dir, 'result.json'), 'w') as f:
        json.dump(result, f, indent=2)

    # 全局汇总表（追加，便于横向对比）
    result_file = os.path.join(args.output_dir, 'results.txt')
    with open(result_file, 'a') as f:
        f.write(f'{args.method}\t{args.backbone}\tseed={args.seed}\t'
                f'val_macro={best_val_acc:.4f}\t'
                f'test_macro={test_m["acc_macro"]:.4f}\t'
                f'test_micro={test_m["acc_micro"]:.4f}\t'
                f'f1_macro={test_m["f1_macro"]:.4f}\t'
                f'sens={test_m["sens_macro"]:.4f}\t'
                f'spec={test_m["spec_macro"]:.4f}\t'
                f'qwk={test_m.get("qwk", 0.):.4f}\t'
                f'mode={test_m.get("mode", 0.):.4f}\t'
                f'top2={test_m.get("top2_acc", 0.):.4f}\t'
                f'ece={test_m.get("ece", 0.):.4f}\t'
                f'{run_name}\n')
    print(f'Results saved to {run_dir}/result.json')
    print(f'Summary appended to {result_file}')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted.')
        os._exit(0)
