"""
RC (Risk-Consistent) 和 CC (Classifier-Consistent) 损失。
来源：Feng et al., "Provably Consistent Partial-Label Learning", NeurIPS 2020.

核心思想：
    对候选标签集内的每个标签分配权重，加权求和得到损失。
    RC：权重 = 1/|S|（均匀）
    CC：权重由当前模型的置信度决定（置信越高权重越大）

论文公式：
    L_RC = (1/|S|) * sum_{j in S} CE(x, j)
    L_CC = sum_{j in S} p_j / sum_{k in S} p_k * CE(x, j)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RCLoss(nn.Module):
    """Risk-Consistent loss：候选标签内均匀加权。"""

    def forward(self, logits: torch.Tensor,
                partial_labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:         (B, C) 模型输出 logits
            partial_labels: (B, C) 0/1 候选标签矩阵
        """
        log_probs = F.log_softmax(logits, dim=1)          # (B, C)
        # 只在候选标签上计算 CE，均匀加权
        masked = -log_probs * partial_labels               # (B, C)
        loss = masked.sum(dim=1) / partial_labels.sum(dim=1).clamp(min=1)
        return loss.mean()


class CCLoss(nn.Module):
    """Classifier-Consistent loss：按当前模型置信度加权。"""

    def forward(self, logits: torch.Tensor,
                partial_labels: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)   # (B, C)
        probs     = log_probs.exp()                # (B, C)

        # 只在候选标签上归一化置信度作为权重
        masked_probs = probs * partial_labels                          # (B, C)
        weights = masked_probs / masked_probs.sum(dim=1, keepdim=True).clamp(min=1e-9)

        loss = -(weights.detach() * log_probs * partial_labels).sum(dim=1)
        return loss.mean()
