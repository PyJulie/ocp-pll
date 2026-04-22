"""
PRODEN: PROgressive partial label lEarNing.
来源：Lv et al., "Progressive Identification of True Labels for Partial-Label Learning", ICML 2020.

核心思想：
    维护一个标签置信度矩阵 W (N, C)，记录每个样本各候选标签的当前置信度。
    训练过程中用模型预测概率不断更新 W，让置信度向真实标签收敛。

    损失：L = -sum_{j in S} W_ij * log p_j
    更新：W_ij ← W_ij * p_j，然后在候选集内归一化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PRODENLoss(nn.Module):
    """
    Args:
        num_samples: 训练集样本数 N
        num_classes: 类别数 C
        partial_labels: (N, C) 初始候选标签矩阵（0/1）
    """

    def __init__(self, num_samples: int, num_classes: int,
                 partial_labels: torch.Tensor):
        super().__init__()
        # 初始化：候选集内均匀分配置信度
        W = partial_labels.float().clone()
        W = W / W.sum(dim=1, keepdim=True).clamp(min=1e-9)
        # 注册为 buffer，不参与梯度计算
        self.register_buffer('W', W)
        self.register_buffer('partial_labels', partial_labels.float())

    def forward(self, logits: torch.Tensor,
                indices: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, C)
            indices: (B,) 当前 batch 样本在全量数据集中的索引
        """
        log_probs = F.log_softmax(logits, dim=1)   # (B, C)
        w = self.W[indices]                         # (B, C) 当前置信度权重

        loss = -(w * log_probs).sum(dim=1).mean()
        return loss

    @torch.no_grad()
    def update(self, logits: torch.Tensor, indices: torch.Tensor):
        """用当前 batch 的模型预测更新置信度矩阵 W。"""
        probs = F.softmax(logits, dim=1)            # (B, C)
        w = self.W[indices]                         # (B, C)

        # 乘以预测概率后在候选集内归一化
        w_new = w * probs
        w_new = w_new * self.partial_labels[indices]
        w_new = w_new / w_new.sum(dim=1, keepdim=True).clamp(min=1e-9)

        self.W[indices] = w_new
