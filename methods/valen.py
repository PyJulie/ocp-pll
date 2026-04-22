"""
VALEN: Variational Label Enhancement for Instance-Dependent Partial Label Learning.
来源：Xu et al., NeurIPS 2021. 官方仓库 https://github.com/palm-ml/valen

核心思想：
    对每个样本用 VAE 式推断建模候选标签生成过程：
      - Encoder：将样本特征 φ(x) 映射为 Dirichlet 参数 α（候选集内方向）
      - 用 Dirichlet 采样得到软标签分布 d
      - Decoder：从 d 重建输入特征（重建损失）
      - L_total = α*L_rec + β*L_alpha(KL) + γ*L_d(CE on α) + θ*L_o(CE on f output)
      - L_alpha: KL(Dir(α) || Dir(prior))，prior_alpha=1（均匀 Dirichlet）

适配说明：
    - 官方需要 kNN 邻接矩阵（从特征预先计算）；本版本跳过图重建损失 L_recA
    - Encoder/Decoder 为轻量 MLP，作用于 backbone 输出特征
    - 官方使用 SGD + 5 折交叉验证；本版本用 AdamW + train/val/test split
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.dirichlet import Dirichlet


# ── 官方工具函数（直接移植）────────────────────────────────────────

def partial_loss_valen(output: torch.Tensor,
                       partial_weight: torch.Tensor,
                       eps: float = 1e-12):
    """
    官方 utils/utils_loss.py: partial_loss
    PRODEN-style CE + 返回更新后的软标签。
    """
    probs = F.softmax(output, dim=1)
    l = partial_weight * torch.log(probs + eps)
    loss = -l.sum() / l.size(0)
    # 更新软标签：在候选集内按当前预测归一化
    revised = partial_weight.clone()
    revised[revised > 0] = 1.0
    revised = revised * probs.clone().detach()
    revised = revised / revised.sum(dim=1, keepdim=True).clamp(min=eps)
    return loss, revised


def alpha_loss(alpha: torch.Tensor,
               prior_alpha: torch.Tensor) -> torch.Tensor:
    """
    官方 utils/utils_loss.py: alpha_loss
    KL(Dir(alpha) || Dir(prior_alpha))
    """
    KLD = (torch.mvlgamma(alpha.sum(1), p=1)
           - torch.mvlgamma(alpha, p=1).sum(1)
           - torch.mvlgamma(prior_alpha.sum(1), p=1)
           + torch.mvlgamma(prior_alpha, p=1).sum(1)
           + ((alpha - prior_alpha) * (
               torch.digamma(alpha)
               - torch.digamma(alpha.sum(dim=1, keepdim=True))
           )).sum(1))
    return KLD.mean()


def revised_target(d: torch.Tensor, new_d: torch.Tensor,
                   correct: float = 1.0) -> torch.Tensor:
    """
    官方 utils/utils_loss.py: revised_target
    在候选集内按 d 重新归一化软标签。
    """
    revised = new_d.clone()
    revised[revised > 0] = 1.0
    revised = revised * d.clone().detach()
    revised = revised / revised.sum(dim=1, keepdim=True).clamp(min=1e-12)
    return revised


# ── VALEN 封装 ────────────────────────────────────────────────────

class VALENEncoder(nn.Module):
    """轻量 MLP Encoder：feat_dim → hidden → num_classes（Dirichlet α 参数）"""
    def __init__(self, feat_dim: int, num_classes: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VALENDecoder(nn.Module):
    """轻量 MLP Decoder：num_classes → hidden → feat_dim（特征重建）"""
    def __init__(self, num_classes: int, feat_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_classes, hidden),
            nn.ReLU(),
            nn.Linear(hidden, feat_dim),
        )

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return self.net(d)


class VALEN(nn.Module):
    """
    VALEN 完整框架（适配 ViT backbone）。

    Args:
        backbone, classifier: f 网络（主分类器）
        feat_dim:    backbone 输出维度
        num_classes: 类别数
        partial_labels: (N, C) 初始候选标签矩阵（0/1）
        alpha_w:     L_rec 权重（官方 α，默认 0.01）
        beta_w:      L_alpha（KL）权重（官方 β，默认 1）
        gamma_w:     L_d（CE on encoder output）权重（官方 γ，默认 1）
        theta_w:     L_o（CE on classifier output）权重（官方 θ，默认 1）
        correct:     软标签修正系数（官方默认 1.0）
        warmup_epochs: 热身 epoch 数（只用 L_o，官方默认 warm_up）
    """

    def __init__(self, backbone: nn.Module, classifier: nn.Module,
                 feat_dim: int, num_classes: int,
                 partial_labels: torch.Tensor,
                 alpha_w: float = 0.01,
                 beta_w:  float = 1.0,
                 gamma_w: float = 1.0,
                 theta_w: float = 1.0,
                 correct: float = 1.0,
                 warmup_epochs: int = 10):
        super().__init__()
        self.backbone   = backbone
        self.classifier = classifier
        self.alpha_w    = alpha_w
        self.beta_w     = beta_w
        self.gamma_w    = gamma_w
        self.theta_w    = theta_w
        self.correct    = correct
        self.warmup_epochs = warmup_epochs
        self.num_classes   = num_classes

        # Encoder / Decoder（作用于 backbone 输出特征）
        self.enc = VALENEncoder(feat_dim, num_classes)
        self.dec = VALENDecoder(num_classes, feat_dim)

        pl = (partial_labels > 0).float()
        o  = pl / pl.sum(dim=1, keepdim=True).clamp(min=1)

        self.register_buffer('o_array',       o.clone())   # encoder 的软标签
        self.register_buffer('d_array',       o.clone())   # classifier 的软标签
        self.register_buffer('partial_labels', pl)

        # Dirichlet 先验：均匀 Dir(1,...,1)
        self.register_buffer('prior_alpha',
                             torch.ones(1, num_classes))

    def forward(self, x: torch.Tensor):
        return self.classifier(self.backbone(x))

    def warmup_loss(self, logits: torch.Tensor, index: torch.Tensor):
        """热身阶段：只用 partial_loss（与 PRODEN 等价）"""
        loss, new_o = partial_loss_valen(logits, self.o_array[index].clone())
        return loss, new_o

    def compute_loss(self, x: torch.Tensor,
                     partial: torch.Tensor,
                     index: torch.Tensor,
                     epoch: int) -> torch.Tensor:
        """
        Args:
            x:       (B, C, H, W)
            partial: (B, num_classes) 候选标签
            index:   (B,) 样本索引
            epoch:   当前 epoch
        """
        feat   = self.backbone(x)
        logits = self.classifier(feat)

        if epoch < self.warmup_epochs:
            # 热身：只用 PRODEN loss
            loss, new_o = self.warmup_loss(logits, index)
            with torch.no_grad():
                self.o_array[index] = new_o.detach()
                self.d_array[index] = new_o.detach()
            return loss

        # ── 主训练阶段 ──

        # Encoder：feat → alpha
        alpha_raw = self.enc(feat.detach())   # 不让 encoder 影响 backbone

        # 准备 s_alpha（候选集内归一化 softmax，clamp 保证 > 0）
        s_alpha = F.softmax(alpha_raw, dim=1)
        revised = self.partial_labels[index].clone()
        s_alpha = s_alpha * revised
        s_alpha = s_alpha / s_alpha.sum(dim=1, keepdim=True).clamp(min=1e-9) + 1e-2

        # L_d：encoder output 上的 partial CE
        L_d, new_o = partial_loss_valen(alpha_raw, self.o_array[index].clone())

        # Dirichlet α（数值稳定）
        alpha_stable = F.hardtanh(torch.exp(alpha_raw / 4), min_val=1e-2, max_val=30)

        # L_alpha：KL 散度
        L_alpha = alpha_loss(alpha_stable, self.prior_alpha.expand(x.size(0), -1))

        # Dirichlet 采样
        dir_machine = Dirichlet(s_alpha.detach().clamp(min=1e-6))
        d = dir_machine.rsample()   # (B, C)

        # Decoder：d → 重建 feat
        feat_hat = self.dec(d)
        L_recx = 0.01 * F.mse_loss(feat_hat, feat.detach())
        L_recy = 0.01 * F.binary_cross_entropy_with_logits(d, partial)
        L_rec  = L_recx + L_recy

        # L_o：classifier output 上的 partial CE
        L_o, new_d = partial_loss_valen(logits, self.d_array[index].clone())

        total = (self.alpha_w * L_rec +
                 self.beta_w  * L_alpha +
                 self.gamma_w * L_d +
                 self.theta_w * L_o)

        # 更新软标签
        with torch.no_grad():
            new_d_revised = revised_target(d.detach(), new_d, self.correct)
            new_d_revised = self.correct * new_d_revised + \
                            (1 - self.correct) * self.partial_labels[index]
            self.d_array[index] = new_d_revised
            self.o_array[index] = new_o.detach()

        return total
