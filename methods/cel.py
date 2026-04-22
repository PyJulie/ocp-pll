"""
CEL: Mixed Blessing - Class-Wise Embedding guided Instance-Dependent Partial Label Learning.
来源：Yang et al., KDD 2025. 官方仓库 https://github.com/Yangfc-ML/CEL

核心思想：
    1. Class_Associative_Loss (CAL)：类别关联对比损失
       - 候选标签相同的两个样本特征作为正对，不同的作为负对
       - 作用在类别维度的 embedding 上
    2. Prototype_Discriminative_Loss (PDL)：原型判别损失
       - 每个类别维护一个 prototype（mean feature），以预测类作为正类
    3. Label_Disambiguation_Loss (LDL)：软标签消歧损失
       - 用 EMA 更新的置信度做 CE loss（类似 PRODEN）

适配说明：
    - 官方使用 CWENet，输出 class-wise embedding (B, C, D)
    - 本版本共享 backbone 得到 (B, D) 特征，用线性层投影为 (B, C, D_proj)
    - 需要两个增强视图（w/s），用数据集的随机增强自然满足
    - 原型在每个 epoch 内在线更新（running mean）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy


# ── 官方损失函数（直接移植并适配）────────────────────────────────

class ClassAssociativeLoss(nn.Module):
    """
    官方 Class_Associative_Loss。
    输入 features: (B, C, D_proj)（类别维度的 embedding）
    正对 mask：两个样本的候选标签集有重叠则为正对。
    """

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, features_w: torch.Tensor,
                features_s: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features_w: (B, C, D) 弱增强视图的类别 embedding
            features_s: (B, C, D) 强增强视图的类别 embedding
            labels:     (B, C) 0/1 候选标签
        """
        labels_exp  = labels.unsqueeze(1)           # (B, 1, C)
        labels_neg  = (1 - labels).unsqueeze(1)

        mask_pos = labels_exp * labels_exp.transpose(1, 2).float()   # (B, C, C)
        mask_neg = labels_neg * labels_neg.transpose(1, 2).float()
        mask_pos_final = mask_pos
        mask_neg_final = 1 - mask_pos - mask_neg

        # 去掉对角
        idx = torch.arange(labels.shape[1], device=labels.device)
        mask_pos_final[:, idx, idx] = 0
        mask_neg_final[:, idx, idx] = 0

        dot_w = torch.matmul(features_w, features_w.transpose(-1, -2))   # (B, C, C)
        dot_s = torch.matmul(features_s, features_s.transpose(-1, -2))

        def pair_loss(dot, mask_p, mask_n):
            pos = (mask_p * dot).sum(dim=(1, 2)) / (mask_p.sum(dim=(1, 2)) + 1e-6)
            neg = (mask_n * dot).abs().sum(dim=(1, 2)) / (mask_n.sum(dim=(1, 2)) + 1e-6)
            return ((1.0 - pos) + self.gamma * neg).mean()

        return pair_loss(dot_w, mask_pos_final, mask_neg_final) + \
               pair_loss(dot_s, mask_pos_final, mask_neg_final)


class PrototypeDiscriminativeLoss(nn.Module):
    """
    官方 Prototype_Discriminative_Loss。
    以当前 batch 中预测类（argmax of output * candidate）为正类，与 prototype 比较。
    """

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, features_w: torch.Tensor,
                features_s: torch.Tensor,
                prototypes: torch.Tensor,
                output: torch.Tensor,
                candidate_label: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features_w/s: (B, D) 弱/强视图特征（1-D，适配 ViT）
            prototypes:   (C, D) 每类的原型向量
            output:       (B, C) 分类 logits
            candidate_label: (B, C) 候选标签
        """
        B, C = output.shape
        # 预测类：候选集内 softmax 最大值
        pred = (F.softmax(output, dim=1) * candidate_label).argmax(dim=1)  # (B,)

        # 与原型的点积
        dot_w = features_w @ prototypes.T   # (B, C)
        dot_s = features_s @ prototypes.T

        # 正类：pred 所对应列，负类：pred 行的其余列
        pos_w = dot_w[torch.arange(B), pred]           # (B,)
        pos_s = dot_s[torch.arange(B), pred]

        neg_mask = torch.ones(B, C, device=output.device, dtype=torch.bool)
        neg_mask[torch.arange(B), pred] = False

        neg_w = dot_w[neg_mask].view(B, C - 1).abs().mean(dim=1)
        neg_s = dot_s[neg_mask].view(B, C - 1).abs().mean(dim=1)

        loss = ((1.0 - pos_w) + self.gamma * neg_w).mean() + \
               ((1.0 - pos_s) + self.gamma * neg_s).mean()
        return loss


class LabelDisambiguationLoss(nn.Module):
    """
    官方 Label_Disambiguation_Loss（直接移植）。
    用 EMA 维护每个样本的软标签置信度，做 CE loss。
    """

    def __init__(self, n_samples: int, n_classes: int,
                 partial_labels: torch.Tensor,
                 ema_weight: float = 0.9):
        super().__init__()
        self.ema_weight = ema_weight
        pl   = (partial_labels > 0).float()
        conf = pl / pl.sum(dim=1, keepdim=True).clamp(min=1)
        self.register_buffer('predicted_score', conf)
        self.register_buffer('partial_labels',  pl)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, index: torch.Tensor):
        """官方 update_predicted_score（直接移植）"""
        pl      = self.partial_labels[index]
        new_w   = F.softmax(logits, dim=1)
        revised = pl * new_w
        revised = revised / revised.sum(dim=1, keepdim=True).clamp(min=1e-9)
        w = self.ema_weight
        self.predicted_score[index] = w * self.predicted_score[index] + (1 - w) * revised

    def forward(self, logits_w: torch.Tensor,
                logits_s: torch.Tensor,
                index: torch.Tensor) -> torch.Tensor:
        """两个视图各算一次 CE，求和"""
        conf    = self.predicted_score[index].detach()
        log_w   = F.log_softmax(logits_w, dim=1)
        log_s   = F.log_softmax(logits_s, dim=1)
        loss_w  = -(conf * log_w).sum(dim=1).mean()
        loss_s  = -(conf * log_s).sum(dim=1).mean()
        return loss_w + loss_s


# ── CEL 完整封装 ──────────────────────────────────────────────────

class CEL(nn.Module):
    """
    CEL 框架（适配 ViT backbone）。

    Args:
        backbone, classifier: student 编码器 + 分类头
        feat_dim:    backbone 输出维度
        num_classes: 类别数
        partial_labels: (N, C) 初始候选标签
        proj_dim:    类别 embedding 投影维度
        lambda1:     CAL 权重
        lambda2:     PDL 权重
        wp_epochs:   warm-up epoch 数（官方只用 LDL+CAL，之后加 PDL）
        gamma:       CAL/PDL 的负对权重
        ema_weight:  LDL 的 EMA 系数
    """

    def __init__(self, backbone: nn.Module, classifier: nn.Module,
                 feat_dim: int, num_classes: int,
                 partial_labels: torch.Tensor,
                 proj_dim: int = 128,
                 lambda1: float = 0.1,
                 lambda2: float = 0.1,
                 wp_epochs: int = 10,
                 gamma: float = 2.0,
                 ema_weight: float = 0.9):
        super().__init__()
        self.backbone   = backbone
        self.classifier = classifier
        self.lambda1    = lambda1
        self.lambda2    = lambda2
        self.wp_epochs  = wp_epochs
        self.num_classes = num_classes

        # 类别 embedding 投影：(B, D) → (B, C, proj_dim)
        # 每个类别一套投影权重
        self.class_proj = nn.Linear(feat_dim, num_classes * proj_dim)
        self.proj_dim   = proj_dim

        # 类别原型（online 更新的 running mean）
        self.register_buffer('prototypes',   torch.zeros(num_classes, feat_dim))
        self.register_buffer('proto_counts', torch.zeros(num_classes))

        self.cal_loss = ClassAssociativeLoss(gamma=gamma)
        self.pdl_loss = PrototypeDiscriminativeLoss(gamma=gamma)
        self.ldl_loss = LabelDisambiguationLoss(
            partial_labels.size(0), num_classes, partial_labels, ema_weight
        )

        # gradient checkpointing：节省双视图 forward 的激活图显存
        if hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(True)

    def forward(self, x: torch.Tensor):
        return self.classifier(self.backbone(x))

    @torch.no_grad()
    def update_prototypes(self, feat: torch.Tensor, logits: torch.Tensor,
                          partial: torch.Tensor):
        """用当前 batch 更新每类 prototype（running mean）"""
        pred = (F.softmax(logits, dim=1) * partial).argmax(dim=1)   # (B,)
        for c in range(self.num_classes):
            mask = pred == c
            if mask.sum() > 0:
                self.prototypes[c]   = 0.9 * self.prototypes[c] + \
                                       0.1 * feat[mask].mean(dim=0)
                self.proto_counts[c] += mask.sum()

    def compute_loss(self, x_w: torch.Tensor, x_s: torch.Tensor,
                     partial: torch.Tensor, index: torch.Tensor,
                     epoch: int) -> torch.Tensor:
        """
        Args:
            x_w, x_s:  弱/强增强视图图像 (B, C, H, W)
            partial:    (B, num_classes) 候选标签
            index:      (B,) 样本索引
            epoch:      当前 epoch
        """
        # 两个视图的特征和 logits
        feat_w  = self.backbone(x_w)
        feat_s  = self.backbone(x_s)
        logits_w = self.classifier(feat_w)
        logits_s = self.classifier(feat_s)

        # LDL（主分类损失）
        loss_ldl = self.ldl_loss(logits_w, logits_s, index)

        # 类别 embedding for CAL: (B, C, proj_dim)
        feat_w_norm = F.normalize(feat_w, dim=1)
        feat_s_norm = F.normalize(feat_s, dim=1)
        cw_w = self.class_proj(feat_w_norm).view(-1, self.num_classes, self.proj_dim)
        cw_s = self.class_proj(feat_s_norm).view(-1, self.num_classes, self.proj_dim)
        cw_w = F.normalize(cw_w, dim=-1)
        cw_s = F.normalize(cw_s, dim=-1)

        # CAL
        loss_cal = self.cal_loss(cw_w, cw_s, partial)

        # PDL（warmup 后加入）
        if epoch >= self.wp_epochs:
            proto_norm = F.normalize(self.prototypes, dim=1)
            loss_pdl = self.pdl_loss(feat_w_norm, feat_s_norm,
                                     proto_norm, logits_w, partial)
        else:
            loss_pdl = torch.tensor(0.0, device=x_w.device)

        # 更新
        with torch.no_grad():
            self.ldl_loss.update(logits_w.detach(), index)
            self.update_prototypes(feat_w.detach(), logits_w.detach(), partial)

        return loss_ldl + self.lambda1 * loss_cal + self.lambda2 * loss_pdl
