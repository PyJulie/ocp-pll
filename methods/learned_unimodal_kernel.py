"""
LearnableUnimodalKernel — the core UCOR module.

Replaces the fixed Gaussian ordinal kernel K_sigma with a learnable, unimodal-symmetric
Toeplitz affinity matrix. Parametrization guarantees monotone-decreasing w[|i-j|] by
construction (softplus + cumulative-log-accumulation), so no post-hoc projection needed.

Usage:
    kernel = LearnableUnimodalKernel(n_classes=5)
    K = kernel()                    # (C, C), symmetric, unimodal, w[0]=1
    log_K = kernel.log_kernel()     # (C, C), for numerically stable ops

At init, produces K ≈ identity (very sharp). To start from a Gaussian of width σ₀, use
init_from_sigma(sigma=1.0) to warm-start.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableUnimodalKernel(nn.Module):
    """
    Parameters: (C-1) raw scalars representing log-step-sizes.
    Forward: constructs K[i,j] = w[|i-j|] where:
        d[k] = softplus(raw[k]) > 0
        log_w[0] = 0
        log_w[r] = -sum_{j<r} d[j]
        w = exp(log_w)   # monotone decreasing, w[0]=1
        K[i,j] = w[|i-j|]
    """
    def __init__(self, n_classes: int, init_sigma: float | None = 1.0):
        super().__init__()
        self.n_classes = n_classes
        # C-1 free scalars controlling the per-step decay
        self.raw_deltas = nn.Parameter(torch.zeros(max(n_classes - 1, 1)))
        if init_sigma is not None and n_classes > 1:
            self.init_from_sigma(init_sigma)

    @torch.no_grad()
    def init_from_sigma(self, sigma: float):
        """Set raw_deltas so that initial K equals a Gaussian with width sigma."""
        # Gaussian: log w_target[r] = -r^2 / (2 sigma^2)
        # We have log w[r] = -sum_{j<r} d[j], so d[r-1] = log w[r-1] - log w[r] = (2r-1)/(2 sigma^2)
        rs = torch.arange(1, self.n_classes, dtype=torch.float32)
        d_target = (2 * rs - 1) / (2 * sigma ** 2)   # positive, increasing
        # softplus(raw) = d_target  ->  raw = log(exp(d_target) - 1)
        raw = torch.log(torch.expm1(d_target.clamp(min=1e-6)))
        self.raw_deltas.copy_(raw)

    def _weights(self) -> torch.Tensor:
        """Return w ∈ R^C, w[0]=1, monotone decreasing, w[r] > 0 for all r."""
        C = self.n_classes
        if C == 1:
            return torch.ones(1, device=self.raw_deltas.device)
        d = F.softplus(self.raw_deltas)                 # (C-1,), positive
        log_w = torch.cat([
            torch.zeros(1, device=d.device),
            -torch.cumsum(d, dim=0),
        ])                                              # (C,)
        return log_w.exp()                              # (C,), w[0]=1, decreasing

    def forward(self) -> torch.Tensor:
        """Construct the C×C symmetric Toeplitz kernel."""
        w = self._weights()                             # (C,)
        idx = torch.arange(self.n_classes, device=w.device)
        dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()   # (C, C)
        return w[dist]                                  # (C, C)

    def log_kernel(self) -> torch.Tensor:
        """Log-kernel for numerical stability when needed."""
        C = self.n_classes
        if C == 1:
            return torch.zeros(1, 1, device=self.raw_deltas.device)
        d = F.softplus(self.raw_deltas)
        log_w = torch.cat([
            torch.zeros(1, device=d.device),
            -torch.cumsum(d, dim=0),
        ])
        idx = torch.arange(C, device=d.device)
        dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()
        return log_w[dist]

    def effective_sigma(self) -> float:
        """Diagnostic: compute the 'equivalent Gaussian sigma' from learned weights."""
        with torch.no_grad():
            w = self._weights()
            # Fit: log w[r] ≈ -r^2/(2 σ^2) -> σ^2 ≈ -r^2 / (2 log w[r])
            # Use r = C//2 for stability
            r = max(1, (self.n_classes - 1) // 2)
            if r == 0:
                return float('inf')
            log_w_r = float(torch.log(w[r]).clamp(min=-20))
            if log_w_r >= 0:
                return float('inf')
            return math.sqrt(-(r ** 2) / (2 * log_w_r))
