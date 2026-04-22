"""
IDGP-UCOR — IDGP with a LEARNABLE unimodal-constrained ordinal kernel.

Replaces fixed K_sigma in IDGP-Ord. Both usages (centrality init, ranking regularization)
now work with the learned kernel. Ranking loss uses learned kernel-implied distances
via ord_dist (which stays fixed as |i-j|, but margin can be scaled by learned decay).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.idgp import (weighted_ce_f, weighted_ce_f_with_g,
                          weighted_ce_g, weighted_ce_g_with_f,
                          noisy_output)
from methods.learned_unimodal_kernel import LearnableUnimodalKernel


class IDGPUCORLoss(nn.Module):
    """IDGP + Learnable Unimodal Ordinal Kernel."""

    def __init__(self, feat_dim: int, n_samples: int, n_classes: int,
                 partial_labels: torch.Tensor,
                 init_sigma: float = 1.0,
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

        self.g_head = nn.Linear(feat_dim, n_classes)

        # Learnable unimodal kernel
        self.kernel = LearnableUnimodalKernel(n_classes, init_sigma=init_sigma)

        pl = (partial_labels > 0).float()

        # C1: ordinal centrality init using warm-started kernel
        with torch.no_grad():
            K0 = self.kernel().to(pl.device)
            affinity = pl @ K0
            d = affinity * pl
            d = d / d.sum(dim=1, keepdim=True).clamp(min=1e-9)

        self.register_buffer('d_array',        d.clone())
        self.register_buffer('b_array',        pl.clone())
        self.register_buffer('partial_labels', pl.clone())

        self.kl_f = nn.KLDivLoss(reduction='batchmean')
        self.kl_g = nn.KLDivLoss(reduction='batchmean')

    def kernel_params(self):
        return self.kernel.parameters()

    def _ranking_loss(self, logits, d_array_batch):
        """
        Ordinal ranking regularization. Uses LEARNED kernel to define the margin:
        classes that the learned kernel considers far should have larger margin
        to the classes the kernel considers close. Margin = -log(w[d_far]/w[d_close])
        so pairs deemed dissimilar by the learned kernel need a larger logit separation.
        """
        B, C = logits.shape
        pred = d_array_batch.argmax(dim=1)

        cls_idx = torch.arange(C, device=logits.device).float()
        ord_dist = (cls_idx.unsqueeze(0) - pred.unsqueeze(1).float()).abs()

        # Learned weights as a function of distance
        # self.kernel._weights() returns w[0], w[1], ..., w[C-1]
        w = self.kernel._weights()                      # (C,), differentiable

        total_loss = torch.tensor(0.0, device=logits.device)
        n_pairs = 0

        for d_close in range(self.rank_window):
            for d_far in range(d_close + 1, min(self.rank_window + 1, C)):
                mask_close = (ord_dist == d_close)
                mask_far   = (ord_dist == d_far)

                logit_close = (logits * mask_close.float()).sum(dim=1) / mask_close.float().sum(dim=1).clamp(min=1)
                logit_far   = (logits * mask_far.float()).sum(dim=1) / mask_far.float().sum(dim=1).clamp(min=1)

                # Margin scales with learned kernel ratio (larger when kernel decays faster)
                margin = torch.log(w[d_close] / w[d_far].clamp(min=1e-6))  # differentiable
                pair_loss = F.relu(margin + logit_far - logit_close)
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

        # UCOR ranking uses learned kernel margins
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

        new_d = f_out * targets
        new_d = new_d / new_d.sum(dim=1, keepdim=True).clamp(min=1e-9)
        self.d_array[index] = new_d

        self.b_array[index] = g_out * targets
