"""
CAVL: Class Activation Value for Partial Label Learning.
来源：Zhang et al., ICLR 2022. 官方仓库 https://github.com/SII-Ferenas/CAVL

核心思想：
    定义 Class Activation Value (CAV):
        cav_j(x) = f_j(x) · |1 - f_j(x)|
    对每个样本，在候选标签集内选 CAV 最大的类作为伪标签，
    将 PLL 转换为标准监督学习（CE loss with one-hot pseudo label）。

与 RC 的区别：
    RC 用整个候选集的加权 CE，置信度用模型概率归一化；
    CAVL 直接选 argmax(CAV) 作为硬伪标签，每个 batch 更新一次。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CAVLoss(nn.Module):
    """
    CAVL 训练封装。

    Args:
        n_samples:      训练集大小
        n_classes:      类别数
        partial_labels: (N, C) 初始候选标签矩阵（0/1）
    """

    def __init__(self, n_samples: int, n_classes: int,
                 partial_labels: torch.Tensor):
        super().__init__()
        pl = (partial_labels > 0).float()
        # 伪标签置信度初始化：候选集内均匀（与官方一致）
        conf = pl / pl.sum(dim=1, keepdim=True).clamp(min=1)
        self.register_buffer('confidence',    conf)          # (N, C)
        self.register_buffer('partial_labels', pl)           # (N, C)

    def forward(self, logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        """
        RC-style loss（官方 CAVL 主循环使用 rc_loss）。
        """
        log_sm = F.log_softmax(logits, dim=1)
        loss   = -(self.confidence[index] * log_sm).sum(dim=1).mean()
        return loss

    @torch.no_grad()
    def update(self, logits: torch.Tensor,
               partial: torch.Tensor,
               index: torch.Tensor):
        """
        官方 utils_algo.py: confidence_update（直接移植）

        CAV = f_j · |1 - f_j|，在候选集内取 argmax → 硬伪标签。
        """
        probs = torch.softmax(logits, dim=1)
        cav   = probs * torch.abs(1 - probs) * partial   # (B, C)
        pred  = cav.argmax(dim=1)                         # (B,)
        pseudo = F.one_hot(pred, partial.size(1)).float() # (B, C)
        self.confidence[index] = pseudo
