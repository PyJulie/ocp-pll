"""
IDGP + Ordinal: 在 IDGP 基础上增加序数感知改进：
  1. 序数中心性初始化 d_array（替代均匀初始化）
  2. 序数排名正则化 L_rank：强制 f-head logits 满足序数单调性
  3. 实例自适应核宽：σ_i = σ_base × (1 + β × H_i / log C)

β=0 时精确退化为固定核版本。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.idgp import (weighted_ce_f, weighted_ce_f_with_g,
                          weighted_ce_g, weighted_ce_g_with_f,
                          noisy_output)


def build_ordinal_kernel(num_classes: int, sigma: float = 1.0) -> torch.Tensor:
    idx = torch.arange(num_classes, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2
    return torch.exp(-dist2 / (2.0 * sigma ** 2))


class IDGPOrdLoss(nn.Module):
    """
    IDGP + Ordinal-Aware Init & Ranking Regularization.

    与 IDGP 的区别：
      1. d_array 序数中心性初始化（替代均匀），让 f 从更好的起点开始
      2. 新增 L_rank：对 f 的 logits 施加 margin ranking loss，
         强制 logit(closer_to_pred) > logit(farther_from_pred)

    Args:
        sigma:       序数核带宽（默认 1.0）
        lambda_rank: L_rank 权重（默认 0.3）
        rank_window: 排名约束窗口（默认 3）
        warmup_rank: L_rank warmup epoch 数（默认 10）
        其余参数同 IDGP
    """

    def __init__(self, feat_dim: int, n_samples: int, n_classes: int,
                 partial_labels: torch.Tensor,
                 sigma: float = 1.0,
                 beta_adapt: float = 0.0,
                 lambda_rank: float = 0.3,
                 rank_window: int = 3,
                 warmup_rank: int = 10,
                 alpha: float = 1., beta: float = 1.,
                 theta: float = 1., gamma: float = 1.,
                 delta: float = 1., eta: float = 1.,
                 T1: float = 1., T2: float = 1.,
                 lam_ramp: int = 100):
        super().__init__()
        self.alpha_w = alpha; self.beta_w  = beta
        self.theta_w = theta; self.gamma_w = gamma
        self.delta_w = delta; self.eta_w   = eta
        self.T1 = T1;         self.T2 = T2
        self.lam_ramp = lam_ramp
        self.lambda_rank = lambda_rank
        self.rank_window = rank_window
        self.warmup_rank = warmup_rank
        self.n_classes = n_classes
        self.sigma_base = sigma
        self.beta_adapt = beta_adapt

        self.g_head = nn.Linear(feat_dim, n_classes)

        pl = (partial_labels > 0).float()

        # ── 改进 1：序数中心性初始化 d_array ──
        K = build_ordinal_kernel(n_classes, sigma).to(pl.device)
        affinity = pl @ K
        d = affinity * pl
        d = d / d.sum(dim=1, keepdim=True).clamp(min=1e-9)

        self.register_buffer('d_array',        d.clone())
        self.register_buffer('b_array',        pl.clone())
        self.register_buffer('partial_labels', pl.clone())

        self.kl_f = nn.KLDivLoss(reduction='batchmean')
        self.kl_g = nn.KLDivLoss(reduction='batchmean')

    def _adaptive_kernel_batch(self, logits):
        """Per-sample adaptive ordinal kernel. Returns (B, C, C) and (B,) sigma_i."""
        probs = F.softmax(logits, dim=1)
        H = -(probs * torch.log(probs + 1e-9)).sum(dim=1)
        sigma_i = self.sigma_base * (1.0 + self.beta_adapt * H / math.log(self.n_classes))
        idx = torch.arange(self.n_classes, device=logits.device, dtype=torch.float32)
        dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2
        K = torch.exp(-dist2.unsqueeze(0) / (2.0 * sigma_i.view(-1, 1, 1) ** 2))
        return K, sigma_i

    def _ranking_loss(self, logits, d_array_batch):
        """序数排名正则化：距预测标签近的类 logit 应大于远的"""
        B, C = logits.shape
        pred = d_array_batch.argmax(dim=1)

        cls_idx = torch.arange(C, device=logits.device).float()
        ord_dist = (cls_idx.unsqueeze(0) - pred.unsqueeze(1).float()).abs()

        total_loss = torch.tensor(0.0, device=logits.device)
        n_pairs = 0

        if self.beta_adapt > 0:
            # 自适应 margin：不确定样本 margin 更小，排序约束更宽松
            _, sigma_i = self._adaptive_kernel_batch(logits)
            margin_i = 0.1 * self.sigma_base / sigma_i.clamp(min=0.1)  # (B,)
        else:
            margin_i = None

        for d_close in range(self.rank_window):
            for d_far in range(d_close + 1, min(self.rank_window + 1, C)):
                mask_close = (ord_dist == d_close)
                mask_far   = (ord_dist == d_far)

                logit_close = (logits * mask_close.float()).sum(dim=1) / mask_close.float().sum(dim=1).clamp(min=1)
                logit_far   = (logits * mask_far.float()).sum(dim=1) / mask_far.float().sum(dim=1).clamp(min=1)

                if margin_i is not None:
                    pair_loss = F.relu(margin_i + logit_far - logit_close)
                else:
                    pair_loss = F.relu(0.1 + logit_far - logit_close)
                total_loss = total_loss + pair_loss.mean()
                n_pairs += 1

        return total_loss / max(n_pairs, 1)

    def forward(self, feat, logits_f, index, epoch):
        targets = self.partial_labels[index]
        lam = min(epoch / self.lam_ramp, 1.0)

        f_out = F.softmax(logits_f / self.T1, dim=1)

        logits_g = self.g_head(feat.detach())
        g_out    = torch.sigmoid(logits_g / self.T2)

        L_f = weighted_ce_f(f_out, self.d_array[index])

        g_noisy = noisy_output(g_out.detach(), self.d_array[index], targets)
        L_f_g   = weighted_ce_f_with_g(f_out, g_noisy, targets)

        L_g = weighted_ce_g(g_out, self.b_array[index])
        L_g_f = weighted_ce_g_with_f(g_out, f_out.detach(), targets)

        f_consist = self.kl_f(F.log_softmax(logits_f, dim=1), self.d_array[index])
        g_consist = self.kl_g(F.logsigmoid(logits_g),         self.b_array[index])

        L_F = self.alpha_w * L_f + self.beta_w  * L_f_g + lam * self.delta_w * f_consist
        L_G = self.theta_w * L_g + self.gamma_w * L_g_f + lam * self.eta_w   * g_consist

        total = L_F + L_G

        # ── 改进 2：序数排名正则化 ──
        if epoch >= self.warmup_rank:
            L_rank = self._ranking_loss(logits_f, self.d_array[index])
            total = total + self.lambda_rank * L_rank

        return total

    @torch.no_grad()
    def update(self, feat, logits_f, index):
        targets = self.partial_labels[index]

        f_out = F.softmax(logits_f / self.T1, dim=1)
        logits_g = self.g_head(feat.detach())
        g_out    = torch.sigmoid(logits_g / self.T2)

        if self.beta_adapt > 0:
            K_i, _ = self._adaptive_kernel_batch(logits_f)
            smoothed = torch.bmm(f_out.unsqueeze(1), K_i).squeeze(1)  # (B, C)
            new_d = smoothed * targets
        else:
            new_d = f_out * targets
        new_d = new_d / new_d.sum(dim=1, keepdim=True).clamp(min=1e-9)
        self.d_array[index] = new_d

        self.b_array[index] = g_out * targets
