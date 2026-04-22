"""
POP + Ordinal: 在 POP 基础上增加序数感知改进：
  1. 序数中心性初始化（替代均匀初始化）
  2. 序数距离加权净化阈值（距 argmax 远的候选优先修剪）
  3. 实例自适应核宽：σ_i = σ_base × (1 + β × H_i / log C)

β=0 时精确退化为固定核版本。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_ordinal_kernel(num_classes: int, sigma: float = 1.0) -> torch.Tensor:
    idx = torch.arange(num_classes, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2
    return torch.exp(-dist2 / (2.0 * sigma ** 2))


class POPOrdLoss(nn.Module):
    """
    POP + Ordinal-Aware Init & Purification.

    Args:
        n_samples, n_classes, partial_labels: 同 POP
        sigma:          序数核带宽（默认 1.0）
        alpha_purify:   序数距离对净化阈值的加权强度（默认 0.5）
        roll_window, theta, inc, warmup_epochs: 同 POP
    """

    def __init__(self, n_samples: int, n_classes: int,
                 partial_labels: torch.Tensor,
                 sigma: float = 1.0,
                 alpha_purify: float = 0.5,
                 beta_adapt: float = 0.0,
                 roll_window: int = 5,
                 theta: float = 1e-3,
                 inc: float = 1e-3,
                 warmup_epochs: int = 20):
        super().__init__()
        self.roll_window   = roll_window
        self.theta         = theta
        self.inc           = inc
        self.warmup_epochs = warmup_epochs
        self.n_samples     = n_samples
        self.n_classes     = n_classes
        self.alpha_purify  = alpha_purify
        self.sigma_base    = sigma
        self.beta_adapt    = beta_adapt

        pl = (partial_labels > 0).float()

        # ── 改进 1：序数中心性初始化 ──
        K = build_ordinal_kernel(n_classes, sigma).to(pl.device)
        affinity = pl @ K          # (N, C)
        conf = affinity * pl       # 只保留候选
        conf = conf / conf.sum(dim=1, keepdim=True).clamp(min=1e-9)

        self.register_buffer('confidence',      conf.clone())
        self.register_buffer('correction_mask', pl.clone())
        self.register_buffer('ori_partial',     pl.clone())
        self.register_buffer('f_record', torch.zeros(roll_window, n_samples, n_classes))
        if beta_adapt > 0:
            self.register_buffer('_sigma_buffer', torch.full((n_samples,), sigma))
        self._ptr = 0

    def _adaptive_kernel_batch(self, logits):
        """Per-sample adaptive ordinal kernel. Returns (B, C, C) and (B,) sigma_i."""
        probs = F.softmax(logits, dim=1)
        H = -(probs * torch.log(probs + 1e-9)).sum(dim=1)
        sigma_i = self.sigma_base * (1.0 + self.beta_adapt * H / math.log(self.n_classes))
        idx = torch.arange(self.n_classes, device=logits.device, dtype=torch.float32)
        dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2          # (C, C)
        K = torch.exp(-dist2.unsqueeze(0) / (2.0 * sigma_i.view(-1, 1, 1) ** 2))
        return K, sigma_i

    def forward(self, logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        log_sm = F.log_softmax(logits, dim=1)
        loss = -(self.confidence[index] * log_sm).sum(dim=1).mean()
        return loss

    @torch.no_grad()
    def update(self, logits: torch.Tensor, index: torch.Tensor):
        probs = F.softmax(logits, dim=1)
        if self.beta_adapt > 0:
            K_i, sigma_i = self._adaptive_kernel_batch(logits)
            self._sigma_buffer[index] = sigma_i
            smoothed = torch.bmm(probs.unsqueeze(1), K_i).squeeze(1)  # (B, C)
            weighted = smoothed * self.correction_mask[index]
        else:
            weighted = probs * self.correction_mask[index]
        norm = weighted.sum(dim=1, keepdim=True).clamp(min=1e-9)
        self.confidence[index] = weighted / norm

    @torch.no_grad()
    def end_of_epoch(self, epoch: int):
        self.f_record[self._ptr] = self.confidence.clone()
        self._ptr = (self._ptr + 1) % self.roll_window

        if epoch < self.warmup_epochs:
            return
        if epoch % self.roll_window != 0:
            return

        temp = self.f_record.mean(dim=0)
        row_max = temp.max(dim=1, keepdim=True)[0].clamp(min=1e-9)
        temp_norm = temp / row_max

        # ── 改进 2：序数距离加权净化阈值 ──
        argmax_idx = temp.argmax(dim=1)                                     # (N,)
        cls_idx = torch.arange(self.n_classes, device=temp.device).float()
        ord_dist = (cls_idx.unsqueeze(0) - argmax_idx.unsqueeze(1).float()).abs()  # (N, C)

        if self.beta_adapt > 0:
            # 自适应：不确定样本（大 σ_i）净化更保守
            sigma_ratio = self.sigma_base / self._sigma_buffer.clamp(min=0.1)  # (N,)
            effective_theta = self.theta * (1.0 + self.alpha_purify * ord_dist * sigma_ratio.unsqueeze(1))
        else:
            effective_theta = self.theta * (1.0 + self.alpha_purify * ord_dist)

        pre_mask = self.correction_mask.clone()
        self.correction_mask[temp_norm < effective_theta] = 0
        self.correction_mask = self.correction_mask * self.ori_partial

        empty = self.correction_mask.sum(dim=1) == 0
        if empty.any():
            self.correction_mask[empty] = self.ori_partial[empty]

        new_conf = self.confidence * self.correction_mask
        self.confidence = new_conf / new_conf.sum(dim=1, keepdim=True).clamp(min=1e-9)

        changed = (pre_mask != self.correction_mask).sum().item()
        if self.theta < 0.4 and changed < 0.0001 * self.n_samples * self.n_classes:
            self.theta *= (1 + self.inc)
