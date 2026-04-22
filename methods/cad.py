"""
CAD: Class-specific Augmentation based Disentanglement.
来源：Zhao et al., CVPR 2026. 官方仓库 https://github.com/RyanZhaoIc/CAD

适配说明（相对于官方实现）：
  - 官方使用预生成的扩散模型增强图像；本版本使用 CAM-based 在线增强（论文 Sec.3.2 描述）
  - 官方 backbone 为 ResNet；本版本适配 ViT（RETFound），CAM 使用 attention-rollout 替代
  - 损失函数 Sym_CE_loss / WeightedConLoss / pos_neg_norm 完全照搬官方实现

关键组件（与官方一致）：
  1. Sym_CE_loss：对称 CE 损失，候选标签用 p_j，非候选用 1-p_j
  2. pos_neg_norm：归一化置信度权重 omega（候选集内 + 非候选集内分别归一化）
  3. WeightedConLoss：以标签分布相似度为权重的对比损失
  4. Estimator（momentum encoder）+ Classifier（student）双编码器结构
  5. 类别特定增强：对 ViT 用最后一层 attention 权重生成 mask（替代官方扩散模型）
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 官方损失函数（直接移植）────────────────────────────────────────

def pos_neg_norm(un_conf: torch.Tensor, partY: torch.Tensor) -> torch.Tensor:
    """
    官方 model.py: pos_neg_norm
    候选集内 / 非候选集内分别归一化，返回置信度权重 omega。
    """
    part_conf = un_conf * partY
    comp_conf = un_conf * (1 - partY)
    part_conf = part_conf / (part_conf.sum(dim=1, keepdim=True) + 1e-20)
    comp_conf = comp_conf / (comp_conf.sum(dim=1, keepdim=True) + 1e-20)
    return part_conf + comp_conf


def Sym_CE_loss(probs: torch.Tensor,
                confidence: torch.Tensor,
                partY: torch.Tensor) -> torch.Tensor:
    """
    官方 utils/utils_loss.py: Sym_CE_loss
    候选标签: log(p_j), 非候选标签: log(1 - p_j)
    用 confidence (omega) 加权求和。
    """
    partY_ = partY.detach()
    probs  = (1 - partY_) + (2 * partY_ - 1) * probs   # 候选->p_j, 非候选->1-p_j
    loss   = confidence * torch.log(probs + 1e-20)
    return -(loss.sum(dim=1)).mean()


class WeightedConLoss(nn.Module):
    """
    官方 utils/utils_loss.py: WeightedConLoss
    用标签分布相似度（dist_temperature）作为正样本权重的对比损失。
    """

    def __init__(self, temperature: float = 0.12,
                 base_temperature: float = 0.07,
                 dist_temperature: float = 0.1):
        super().__init__()
        self.temperature      = temperature
        self.base_temperature = base_temperature
        self.dist_temperature = dist_temperature

    def forward(self, features: torch.Tensor, dist: torch.Tensor,
                mask: torch.Tensor, batch_size: int) -> torch.Tensor:
        """
        Args:
            features:   (N, D) L2-normalized 特征，前 batch_size 行是 query
            dist:       (N, C) 标签分布（softmax 输出），用于计算权重
            mask:       (batch_size, N) 正样本对 mask（同候选标签 = 1）
            batch_size: query 数量
        """
        if mask is None or mask.sum() == 0:
            return torch.tensor(0.0, device=features.device)

        mask = mask.float()

        # ── 特征对比相似度 ──
        anchor_dot = torch.div(
            torch.matmul(features[:batch_size], features.T),
            self.temperature
        )
        logits_max, _ = torch.max(anchor_dot, dim=1, keepdim=True)
        logits = anchor_dot - logits_max.detach()

        # 去掉自对比
        logits_mask = torch.scatter(
            torch.ones_like(anchor_dot), 1,
            torch.arange(batch_size, device=features.device).view(-1, 1), 0
        )
        mask = logits_mask * mask

        # ── 分布相似度权重 ──
        dist_norm = F.normalize(dist, dim=-1)
        anchor_simi = torch.div(
            torch.matmul(dist_norm[:batch_size], dist_norm.T),
            self.dist_temperature
        )
        simi_max, _ = torch.max(anchor_simi, dim=1, keepdim=True)
        logits_simi = anchor_simi - simi_max.detach()
        exp_simi = torch.exp(logits_simi) * mask
        weight = exp_simi / (exp_simi.sum(dim=1, keepdim=True) + 1e-12)

        # ── 加权对比损失 ──
        exp_logits = torch.exp(logits) * logits_mask
        log_prob   = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        loss = -(self.temperature / self.base_temperature) * (weight * log_prob)
        return loss.sum(dim=1).mean()


# ── ViT attention-based CAM mask ──────────────────────────────────

@torch.no_grad()
def get_attention_mask(backbone: nn.Module, x: torch.Tensor,
                       top_ratio: float = 0.3,
                       epsilon: float = 0.3):
    """
    对 ViT，用最后一层平均 attention 权重生成空间 mask。
    不需要反向传播，效率远高于 Grad-CAM。

    Returns:
        x_aug: (B, C, H, W) 增强后的图像
        mask:  (B, 1, H, W) 0/1 mask
    """
    attn_weights = None

    def hook_fn(module, input, output):
        nonlocal attn_weights
        # timm ViT: output 是 (B, num_heads, L, L) 或经过处理后的结果
        # 取 attn_drop 前的注意力矩阵
        if hasattr(module, 'attn_drop'):
            pass
        attn_weights = output.detach()

    # 注册在最后一个 block 的 attn.softmax（timm ViT）
    target = None
    if hasattr(backbone, 'blocks'):
        last_block = backbone.blocks[-1]
        if hasattr(last_block, 'attn'):
            target = last_block.attn

    if target is None:
        # fallback: 返回原图
        ones = torch.ones(x.size(0), 1, x.size(2), x.size(3), device=x.device)
        return x.detach(), ones

    # 直接读取 attention map（timm 的 Attention 模块在 forward 时存储 attn_weights）
    handle = target.register_forward_hook(
        lambda m, inp, out: setattr(m, '_attn_out', out.detach())
    )
    _ = backbone(x)
    handle.remove()

    raw = getattr(target, '_attn_out', None)   # (B, num_heads, L, L)
    if raw is None or raw.dim() < 4:
        ones = torch.ones(x.size(0), 1, x.size(2), x.size(3), device=x.device)
        return x.detach(), ones

    # CLS token 对 patch tokens 的注意力，平均多头
    # raw[:, :, 0, 1:] -> (B, num_heads, L-1)
    attn = raw[:, :, 0, 1:].mean(dim=1)   # (B, L-1)
    B, L = attn.shape
    grid = int(L ** 0.5)
    if grid * grid != L:
        ones = torch.ones(x.size(0), 1, x.size(2), x.size(3), device=x.device)
        return x.detach(), ones

    cam = attn.view(B, 1, grid, grid)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)

    # 二值化（top_ratio）
    cam_flat  = cam.view(B, -1)
    threshold = cam_flat.quantile(1 - top_ratio, dim=1).view(B, 1, 1, 1)
    mask = (cam >= threshold).float()

    # x'_s = a_s ⊙ x + ε·(1 - a_s) ⊙ x
    x_aug = mask * x.detach() + epsilon * (1 - mask) * x.detach()
    return x_aug, mask


# ── CAD 完整框架 ──────────────────────────────────────────────────

class CAD(nn.Module):
    """
    CAD-CAM，适配 ViT backbone。

    官方双编码器结构：
      - backbone / classifier:       student（Classifier）
      - backbone_k / classifier_k:   momentum teacher（Estimator）
    """

    def __init__(self, backbone: nn.Module, classifier: nn.Module,
                 feat_dim: int, num_classes: int,
                 momentum: float = 0.99,
                 queue_size: int = 4096,
                 feat_temp: float = 0.12,
                 base_temp: float = 0.07,
                 dist_temp: float = 0.1,
                 weight: float = 1.5,
                 top_ratio: float = 0.3,
                 epsilon: float = 0.3):
        super().__init__()
        self.backbone   = backbone
        self.classifier = classifier
        self.momentum   = momentum
        self.weight     = weight
        self.top_ratio  = top_ratio
        self.epsilon    = epsilon
        self.num_classes = num_classes

        # momentum teacher
        self.backbone_k   = copy.deepcopy(backbone)
        self.classifier_k = copy.deepcopy(classifier)
        for p in list(self.backbone_k.parameters()) + list(self.classifier_k.parameters()):
            p.requires_grad_(False)

        # gradient checkpointing：用重计算换显存（对 ViT-L 这种大模型效果显著）
        if hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(True)

        # 对比损失
        self.con_loss_fn = WeightedConLoss(
            temperature=feat_temp,
            base_temperature=base_temp,
            dist_temperature=dist_temp,
        )

        # MoCo 风格队列（官方 queue_size=4096）
        self.queue_size = queue_size
        feat_dim_proj = 128   # 官方用 128-d projection
        self.proj_head   = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim_proj),
        )
        self.proj_head_k = copy.deepcopy(self.proj_head)
        for p in self.proj_head_k.parameters():
            p.requires_grad_(False)

        self.register_buffer('queue_feat',  F.normalize(torch.randn(queue_size, feat_dim_proj), dim=1))
        self.register_buffer('queue_dist',  torch.randn(queue_size, num_classes))
        self.register_buffer('queue_targets', torch.zeros(queue_size, dtype=torch.long))
        self.register_buffer('queue_ptr',   torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _dequeue_enqueue(self, feat: torch.Tensor, dist: torch.Tensor,
                         targets: torch.Tensor):
        B   = feat.size(0)
        ptr = int(self.queue_ptr)
        end = ptr + B
        if end <= self.queue_size:
            self.queue_feat[ptr:end]    = feat
            self.queue_dist[ptr:end]    = dist
            self.queue_targets[ptr:end] = targets
        else:
            tail = self.queue_size - ptr
            self.queue_feat[ptr:]       = feat[:tail]
            self.queue_dist[ptr:]       = dist[:tail]
            self.queue_targets[ptr:]    = targets[:tail]
            self.queue_feat[:B - tail]  = feat[tail:]
            self.queue_dist[:B - tail]  = dist[tail:]
            self.queue_targets[:B-tail] = targets[tail:]
        self.queue_ptr[0] = end % self.queue_size

    @torch.no_grad()
    def update_momentum(self):
        """EMA 更新 teacher（官方 momentum_model，m=0.99）"""
        for p_s, p_t in zip(self.backbone.parameters(), self.backbone_k.parameters()):
            p_t.data = self.momentum * p_t.data + (1 - self.momentum) * p_s.data
        for p_s, p_t in zip(self.classifier.parameters(), self.classifier_k.parameters()):
            p_t.data = self.momentum * p_t.data + (1 - self.momentum) * p_s.data
        for p_s, p_t in zip(self.proj_head.parameters(), self.proj_head_k.parameters()):
            p_t.data = self.momentum * p_t.data + (1 - self.momentum) * p_s.data

    def forward(self, x: torch.Tensor):
        return self.classifier(self.backbone(x))

    def compute_loss(self, x: torch.Tensor,
                     partial_labels: torch.Tensor) -> torch.Tensor:
        """
        官方 train() 的核心逻辑，适配 ViT + CAM 增强。

        Args:
            x:              (B, C, H, W) 输入图像
            partial_labels: (B, num_classes) 0/1 候选标签
        """
        B = x.size(0)
        partial_labels = partial_labels.float()

        # ── Teacher：计算置信度权重 omega（不参与梯度）──
        with torch.no_grad():
            self.backbone_k.eval()
            self.classifier_k.eval()
            feat_k_clean  = self.backbone_k(x)
            logits_k      = self.classifier_k(feat_k_clean)
            probs_k       = F.softmax(logits_k, dim=1)
            omega         = pos_neg_norm(probs_k, partial_labels)   # (B, C)

        # ── Student：原始图像分类损失（Sym_CE_loss）──
        self.backbone.train()
        self.classifier.train()
        feat_s   = self.backbone(x)
        logits_s = self.classifier(feat_s)
        probs_s  = F.softmax(logits_s, dim=1)
        loss_cls = Sym_CE_loss(probs_s, omega.detach(), partial_labels)

        if self.weight == 0:
            return loss_cls

        # ── 类别特定增强（attention-based CAM，无反向传播）──
        # 对每个 batch 内所有候选类别各生成一张增强图
        aug_feats, aug_dists, aug_targets = [], [], []

        for s in range(self.num_classes):
            idx = (partial_labels[:, s] == 1).nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                continue
            x_sub = x[idx]

            with torch.no_grad():
                x_aug, _ = get_attention_mask(
                    self.backbone_k, x_sub,
                    top_ratio=self.top_ratio,
                    epsilon=self.epsilon,
                )
                feat_aug  = self.backbone_k(x_aug)
                feat_proj = F.normalize(self.proj_head_k(feat_aug), dim=1)
                dist_aug  = F.softmax(self.classifier_k(feat_aug), dim=1)

            aug_feats.append(feat_proj)
            aug_dists.append(dist_aug)
            aug_targets.append(torch.full((len(idx),), s,
                                          dtype=torch.long, device=x.device))

        if not aug_feats:
            self._dequeue_enqueue(
                F.normalize(self.proj_head_k(feat_k_clean.detach()), dim=1),
                probs_k, partial_labels.argmax(dim=1)
            )
            return loss_cls

        aug_feat    = torch.cat(aug_feats)     # (M, 128)
        aug_dist    = torch.cat(aug_dists)     # (M, C)
        aug_target  = torch.cat(aug_targets)   # (M,)

        # Student 前向（对增强图）
        feat_q_list, dist_q_list = [], []
        start = 0
        for s in range(self.num_classes):
            idx = (partial_labels[:, s] == 1).nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                continue
            n = len(idx)
            x_aug_s, _ = get_attention_mask(
                self.backbone, x[idx],
                top_ratio=self.top_ratio,
                epsilon=self.epsilon,
            )
            feat_s_aug  = self.backbone(x_aug_s)
            feat_q_list.append(F.normalize(self.proj_head(feat_s_aug), dim=1))
            dist_q_list.append(F.softmax(self.classifier(feat_s_aug), dim=1))
            start += n

        feat_q   = torch.cat(feat_q_list)   # (M, 128)
        dist_q   = torch.cat(dist_q_list)   # (M, C)

        # 拼接 query + key_queue
        all_feat   = torch.cat([feat_q,  aug_feat,  self.queue_feat.clone().detach()])
        all_dist   = torch.cat([dist_q,  aug_dist,  self.queue_dist.clone().detach()])
        all_target = torch.cat([aug_target, aug_target, self.queue_targets.clone().detach()])
        M = feat_q.size(0)

        # 正样本 mask：同候选类别为正对（官方逻辑）
        mask = torch.eq(
            aug_target.view(-1, 1),
            all_target.view(1, -1)
        ).float()   # (M, M + queue_size)

        loss_con = self.con_loss_fn(all_feat, all_dist, mask, batch_size=M)

        # 更新队列
        self._dequeue_enqueue(aug_feat.detach(), aug_dist.detach(), aug_target)

        # |S| 归一化（官方 weight=1.5，此处除以平均候选集大小）
        avg_cands = partial_labels.sum(dim=1).mean().clamp(min=1)
        return loss_cls + (self.weight / avg_cands) * loss_con
