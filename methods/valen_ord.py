"""
VALEN + Ordinal: 在 VALEN 基础上增加序数感知改进：
  1. 序数 Dirichlet 先验（替代均匀 Dir(1,...,1)）
  2. 序数平滑软标签修订（revision 时乘以 probs @ K）
  3. 实例自适应核宽：σ_i = σ_base × (1 + β × H_i / log C)

β=0 时精确退化为固定核版本。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.dirichlet import Dirichlet

from methods.valen import (VALENEncoder, VALENDecoder,
                           partial_loss_valen, alpha_loss, revised_target)


def build_ordinal_kernel(num_classes: int, sigma: float = 1.0) -> torch.Tensor:
    idx = torch.arange(num_classes, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2
    return torch.exp(-dist2 / (2.0 * sigma ** 2))


class VALENOrd(nn.Module):
    """
    VALEN + Ordinal-Aware Dirichlet Prior & Label Revision.

    与 VALEN 的区别：
      1. prior_alpha 不再是均匀 (1,...,1)，而是序数核行和 K.sum(dim=1)
         → KL 正则化偏好序数中心的类
      2. 软标签修订时，probs 先经过序数平滑 (probs @ K) 再掩码归一化
         → 置信度更新考虑序数邻近关系

    Args:
        sigma: 序数核带宽（默认 1.0）
        其余参数同 VALEN
    """

    def __init__(self, backbone: nn.Module, classifier: nn.Module,
                 feat_dim: int, num_classes: int,
                 partial_labels: torch.Tensor,
                 sigma: float = 1.0,
                 beta_adapt: float = 0.0,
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
        self.sigma_base    = sigma
        self.beta_adapt    = beta_adapt

        self.enc = VALENEncoder(feat_dim, num_classes)
        self.dec = VALENDecoder(num_classes, feat_dim)

        pl = (partial_labels > 0).float()

        # ── 改进 1：序数中心性初始化 ──
        K = build_ordinal_kernel(num_classes, sigma).to(pl.device)
        self.register_buffer('K', K)
        affinity = pl @ K
        o = affinity * pl
        o = o / o.sum(dim=1, keepdim=True).clamp(min=1e-9)

        self.register_buffer('o_array',        o.clone())
        self.register_buffer('d_array',        o.clone())
        self.register_buffer('partial_labels', pl)

        # ── 改进 2：序数 Dirichlet 先验 ──
        # prior_alpha 基于序数核行和，使中心类先验更大
        prior = K.sum(dim=1).unsqueeze(0)    # (1, C)
        self.register_buffer('prior_alpha', prior)

    def forward(self, x: torch.Tensor):
        return self.classifier(self.backbone(x))

    def _adaptive_kernel_batch(self, logits):
        """Per-sample adaptive ordinal kernel. Returns (B, C, C) and (B,) sigma_i."""
        probs = F.softmax(logits, dim=1)
        H = -(probs * torch.log(probs + 1e-9)).sum(dim=1)
        sigma_i = self.sigma_base * (1.0 + self.beta_adapt * H / math.log(self.num_classes))
        idx = torch.arange(self.num_classes, device=logits.device, dtype=torch.float32)
        dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2
        K = torch.exp(-dist2.unsqueeze(0) / (2.0 * sigma_i.view(-1, 1, 1) ** 2))
        return K, sigma_i

    def _ordinal_revised_target(self, logits, probs, new_d, targets):
        """序数平滑版软标签修订：probs 先过序数核再掩码归一化"""
        if self.beta_adapt > 0:
            K_i, _ = self._adaptive_kernel_batch(logits)
            smoothed = torch.bmm(probs.unsqueeze(1), K_i).squeeze(1)  # (B, C)
        else:
            smoothed = probs @ self.K                                  # (B, C)
        revised = new_d.clone()
        revised[revised > 0] = 1.0
        revised = revised * smoothed.clone().detach()
        revised = revised / revised.sum(dim=1, keepdim=True).clamp(min=1e-12)
        return revised

    def warmup_loss(self, logits, index):
        loss, new_o = partial_loss_valen(logits, self.o_array[index].clone())
        return loss, new_o

    def compute_loss(self, x, partial, index, epoch):
        feat   = self.backbone(x)
        logits = self.classifier(feat)

        if epoch < self.warmup_epochs:
            loss, new_o = self.warmup_loss(logits, index)
            with torch.no_grad():
                self.o_array[index] = new_o.detach()
                self.d_array[index] = new_o.detach()
            return loss

        # Encoder
        alpha_raw = self.enc(feat.detach())

        s_alpha = F.softmax(alpha_raw, dim=1)
        revised = self.partial_labels[index].clone()
        s_alpha = s_alpha * revised
        s_alpha = s_alpha / s_alpha.sum(dim=1, keepdim=True).clamp(min=1e-9) + 1e-2

        L_d, new_o = partial_loss_valen(alpha_raw, self.o_array[index].clone())

        alpha_stable = F.hardtanh(torch.exp(alpha_raw / 4), min_val=1e-2, max_val=30)

        # ── 改进 2：使用序数 Dirichlet 先验 ──
        L_alpha = alpha_loss(alpha_stable, self.prior_alpha.expand(x.size(0), -1))

        dir_machine = Dirichlet(s_alpha.detach().clamp(min=1e-6))
        d = dir_machine.rsample()

        feat_hat = self.dec(d)
        L_recx = 0.01 * F.mse_loss(feat_hat, feat.detach())
        L_recy = 0.01 * F.binary_cross_entropy_with_logits(d, partial)
        L_rec  = L_recx + L_recy

        L_o, new_d = partial_loss_valen(logits, self.d_array[index].clone())

        total = (self.alpha_w * L_rec +
                 self.beta_w  * L_alpha +
                 self.gamma_w * L_d +
                 self.theta_w * L_o)

        with torch.no_grad():
            probs = F.softmax(logits, dim=1)
            # ── 改进 2：序数平滑软标签修订 ──
            new_d_revised = self._ordinal_revised_target(logits, probs, new_d, revised)
            new_d_revised = self.correct * new_d_revised + \
                            (1 - self.correct) * self.partial_labels[index]
            self.d_array[index] = new_d_revised
            self.o_array[index] = new_o.detach()

        return total
