"""
VALEN-UCOR — VALEN with a LEARNABLE unimodal-constrained ordinal kernel.

Replaces the fixed Gaussian K_sigma in VALEN-Ord with a LearnableUnimodalKernel.
Both key usages (Dirichlet prior from K.sum(dim=1), and probs @ K smoothing in label
revision) now use the learned kernel, so gradients flow back to kernel params.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.dirichlet import Dirichlet

from methods.valen import (VALENEncoder, VALENDecoder,
                           partial_loss_valen, alpha_loss, revised_target)
from methods.learned_unimodal_kernel import LearnableUnimodalKernel


class VALENUCOR(nn.Module):
    """VALEN + Learnable Unimodal Ordinal Kernel."""

    def __init__(self, backbone: nn.Module, classifier: nn.Module,
                 feat_dim: int, num_classes: int,
                 partial_labels: torch.Tensor,
                 init_sigma: float = 1.0,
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

        self.enc = VALENEncoder(feat_dim, num_classes)
        self.dec = VALENDecoder(num_classes, feat_dim)

        # Core novelty: learnable unimodal kernel, warm-started from Gaussian σ=init_sigma
        self.kernel = LearnableUnimodalKernel(num_classes, init_sigma=init_sigma)

        pl = (partial_labels > 0).float()

        # C1: ordinal centrality init — using the initial (Gaussian-warm-started) kernel
        with torch.no_grad():
            K0 = self.kernel().to(pl.device)
            affinity = pl @ K0
            o = affinity * pl
            o = o / o.sum(dim=1, keepdim=True).clamp(min=1e-9)

        self.register_buffer('o_array',        o.clone())
        self.register_buffer('d_array',        o.clone())
        self.register_buffer('partial_labels', pl)

    def kernel_params(self):
        return self.kernel.parameters()

    def forward(self, x: torch.Tensor):
        return self.classifier(self.backbone(x))

    def _ordinal_revised_target(self, probs, new_d):
        """Ordinal-smoothed soft-label revision using LEARNED kernel."""
        K = self.kernel()                                # (C, C), picks up learned weights
        smoothed = probs @ K                             # (B, C)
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

        alpha_raw = self.enc(feat.detach())

        s_alpha = F.softmax(alpha_raw, dim=1)
        revised = self.partial_labels[index].clone()
        s_alpha = s_alpha * revised
        s_alpha = s_alpha / s_alpha.sum(dim=1, keepdim=True).clamp(min=1e-9) + 1e-2

        L_d, new_o = partial_loss_valen(alpha_raw, self.o_array[index].clone())

        alpha_stable = F.hardtanh(torch.exp(alpha_raw / 4), min_val=1e-2, max_val=30)

        # UCOR: prior_alpha now from LEARNED kernel (picks up trained w)
        K = self.kernel()
        prior_alpha = K.sum(dim=1).unsqueeze(0)          # (1, C)
        L_alpha = alpha_loss(alpha_stable, prior_alpha.expand(x.size(0), -1))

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
            new_d_revised = self._ordinal_revised_target(probs, new_d)
            new_d_revised = self.correct * new_d_revised + \
                            (1 - self.correct) * self.partial_labels[index]
            self.d_array[index] = new_d_revised
            self.o_array[index] = new_o.detach()

        return total
