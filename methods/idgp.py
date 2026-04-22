"""
IDGP: Decompositional Generation Process for Instance-Dependent Partial Label Learning.
来源：Qian et al., ICLR 2023. 官方仓库 https://github.com/palm-ml/idgp

核心思想：
    将候选标签生成过程分解为两部分：
      - f（分类器）：预测真实标签 P(Y=y|x)，softmax 输出
      - g（标签选择器）：预测每个标签是否被选为候选 P(s_j=1|x)，sigmoid 输出

    五类损失：
      L_f:   f 的 PRODEN-style 加权 CE（以 d_array 为软标签权重）
      L_f_g: f 的 CE，权重由 g 的输出推导（候选内 g 越小权重越大）
      L_g:   g 的二值 CE（以 b_array 为软目标）
      L_g_f: g 的 BCE，权重由 f 的输出推导（真标签处让 g→0）
      一致性损失：KL(f_outputs || d_array) + KL(g_outputs || b_array)

适配说明：
    - 官方使用独立的 f 和 g 两个模型（共享输入特征）；
      本版本共享 backbone，g 使用独立的 sigmoid 分类头。
    - 官方使用 3 个增强视图；本版本使用 1 个视图（简化，适配医学数据）。
    - 一致性损失保留（KL divergence）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 官方损失函数（直接移植）────────────────────────────────────────

def weighted_ce_f(f_outputs: torch.Tensor,
                  weight: torch.Tensor,
                  eps: float = 1e-12) -> torch.Tensor:
    """L_f: 以 d_array 为权重的 CE。官方 weighted_crossentropy_f"""
    loss = -(weight * torch.log(f_outputs + eps)).sum() / f_outputs.size(0)
    return loss


def weighted_ce_f_with_g(f_outputs: torch.Tensor,
                          g_noisy: torch.Tensor,
                          targets: torch.Tensor,
                          eps: float = 1e-12) -> torch.Tensor:
    """
    L_f_g: g 推导出的权重引导 f 的 CE。
    官方 weighted_crossentropy_f_with_g
    """
    weight = g_noisy.clone().detach() * targets
    weight[weight == 0] = 1.0
    logits1 = (1 - weight) / weight
    logits2 = weight.prod(dim=1, keepdim=True)
    weight  = logits1 * logits2
    weight  = weight * targets
    weight  = weight / weight.sum(dim=1, keepdim=True).clamp(min=eps)
    weight  = weight.detach()
    loss = -(weight * torch.log(f_outputs + eps)).sum() / f_outputs.size(0)
    return loss


def weighted_ce_g(g_outputs: torch.Tensor,
                  weight: torch.Tensor,
                  eps: float = 1e-12) -> torch.Tensor:
    """L_g: 以 b_array 为目标的二值 CE。官方 weighted_crossentropy_g"""
    loss = -(weight * torch.log(g_outputs + eps) +
             (1 - weight) * torch.log(1 - g_outputs + eps)).sum() / g_outputs.size(0)
    return loss


def weighted_ce_g_with_f(g_outputs: torch.Tensor,
                          f_outputs: torch.Tensor,
                          targets: torch.Tensor,
                          eps: float = 1e-12) -> torch.Tensor:
    """
    L_g_f: f 推导出的权重引导 g 的 BCE。
    官方 weighted_crossentropy_g_with_f
    """
    weight = f_outputs.clone().detach() * targets
    weight = weight / weight.sum(dim=1, keepdim=True).clamp(min=eps)
    loss = (-(weight * torch.log(1 - g_outputs + eps)).sum() / g_outputs.size(0) +
            -(targets * torch.log(g_outputs + eps) +
              (1 - targets) * torch.log(1 - g_outputs + eps)).sum() / g_outputs.size(0))
    return loss


def noisy_output(g_outputs: torch.Tensor,
                 d_array: torch.Tensor,
                 targets: torch.Tensor) -> torch.Tensor:
    """官方 noisy_output：翻转 g 在真标签处的输出"""
    _, true_labels = (d_array * targets).max(dim=1)
    pseudo = F.one_hot(true_labels, g_outputs.shape[1]).float().to(g_outputs.device)
    return pseudo * (1 - g_outputs) + (1 - pseudo) * g_outputs


# ── IDGP 封装 ─────────────────────────────────────────────────────

class IDGPLoss(nn.Module):
    """
    IDGP 训练封装（共享 backbone，g 使用独立 sigmoid 头）。

    Args:
        feat_dim:       backbone 输出维度
        n_samples:      训练集大小
        n_classes:      类别数
        partial_labels: (N, C) 初始候选标签矩阵（0/1）
        alpha, beta:    L_f 和 L_f_g 的权重（官方默认均 1）
        theta, gamma:   L_g 和 L_g_f 的权重（官方默认均 1）
        delta, eta:     f/g 一致性损失权重（官方默认均 1）
        T1, T2:         f/g 的 temperature（官方默认均 1）
        lam_ramp:       一致性损失线性 ramp 的总 epoch 数（官方除以 100）
    """

    def __init__(self, feat_dim: int, n_samples: int, n_classes: int,
                 partial_labels: torch.Tensor,
                 alpha: float = 1., beta: float = 1.,
                 theta: float = 1., gamma: float = 1.,
                 delta: float = 1., eta: float = 1.,
                 T1: float = 1., T2: float = 1.,
                 lam_ramp: int = 100):
        super().__init__()
        self.alpha = alpha; self.beta  = beta
        self.theta = theta; self.gamma = gamma
        self.delta = delta; self.eta   = eta
        self.T1 = T1;       self.T2 = T2
        self.lam_ramp = lam_ramp

        # g：独立 sigmoid 分类头（与 backbone 共享特征）
        self.g_head = nn.Linear(feat_dim, n_classes)

        pl = (partial_labels > 0).float()
        # d_array：f 的软标签（候选集内均匀初始化）
        d = pl / pl.sum(dim=1, keepdim=True).clamp(min=1)
        # b_array：g 的软目标（初始化为候选集 mask）
        self.register_buffer('d_array',        d.clone())
        self.register_buffer('b_array',        pl.clone())
        self.register_buffer('partial_labels', pl.clone())

        self.kl_f = nn.KLDivLoss(reduction='batchmean')
        self.kl_g = nn.KLDivLoss(reduction='batchmean')

    def forward(self, feat: torch.Tensor, logits_f: torch.Tensor,
                index: torch.Tensor, epoch: int) -> torch.Tensor:
        """
        Args:
            feat:     (B, D) backbone 输出特征
            logits_f: (B, C) f 的 logits（分类头输出）
            index:    (B,) 样本索引
            epoch:    当前 epoch（用于 lam ramp）
        """
        targets = self.partial_labels[index]
        lam     = min(epoch / self.lam_ramp, 1.0)

        # f 输出
        f_out = F.softmax(logits_f / self.T1, dim=1)

        # g 输出
        logits_g = self.g_head(feat.detach())   # g 不影响 backbone 梯度
        g_out    = torch.sigmoid(logits_g / self.T2)

        # L_f：d_array 加权 CE
        L_f = weighted_ce_f(f_out, self.d_array[index])

        # L_f_g：g 推导权重引导 f
        g_noisy = noisy_output(g_out.detach(), self.d_array[index], targets)
        L_f_g   = weighted_ce_f_with_g(f_out, g_noisy, targets)

        # L_g：b_array 目标的 BCE
        L_g = weighted_ce_g(g_out, self.b_array[index])

        # L_g_f：f 推导权重引导 g
        L_g_f = weighted_ce_g_with_f(g_out, f_out.detach(), targets)

        # 一致性损失
        f_consist = self.kl_f(F.log_softmax(logits_f, dim=1), self.d_array[index])
        g_consist = self.kl_g(F.logsigmoid(logits_g),         self.b_array[index])

        L_F = self.alpha * L_f + self.beta  * L_f_g + lam * self.delta * f_consist
        L_G = self.theta * L_g + self.gamma * L_g_f + lam * self.eta   * g_consist

        return L_F + L_G

    @torch.no_grad()
    def update(self, feat: torch.Tensor, logits_f: torch.Tensor,
               index: torch.Tensor):
        """更新 d_array 和 b_array（每个 batch 后调用）"""
        targets = self.partial_labels[index]

        f_out = F.softmax(logits_f / self.T1, dim=1)
        logits_g = self.g_head(feat.detach())
        g_out    = torch.sigmoid(logits_g / self.T2)

        # update_d：f 在候选集内归一化
        new_d = f_out * targets
        new_d = new_d / new_d.sum(dim=1, keepdim=True).clamp(min=1e-9)
        self.d_array[index] = new_d

        # update_b：g 在候选集内掩码
        self.b_array[index] = g_out * targets
