"""
LWS / LWC: Leveraged Weighted Loss for Partial Label Learning.
来源：Wen et al., ICML 2021 (Oral). 官方仓库 https://github.com/hongwei-wen/LW-loss-for-partial-label

核心思想：
    引入 leverage 参数 β，对候选标签和非候选标签分别加权：
    - LWS (sigmoid 版)：候选 → -log σ(f_j)，非候选 → -β·log(1-σ(f_j))
    - LWC (CE 版)：候选 → -log p_j，非候选 → -β·log(1-p_j)
    用置信度 confidence（动态学习）作为样本权重。

置信度更新：与 PRODEN/RC 一致，用模型当前预测在候选集内归一化。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def lws_loss(outputs: torch.Tensor,
             partialY: torch.Tensor,
             confidence: torch.Tensor,
             index: torch.Tensor,
             lw_weight: float,
             lw_weight0: float) -> torch.Tensor:
    """
    官方 utils_loss.py: lws_loss（直接移植）

    Args:
        outputs:    (B, C) logits
        partialY:   (B, C) 0/1 候选标签
        confidence: (N, C) 全集置信度矩阵
        index:      (B,) 样本索引
        lw_weight:  非候选项权重 β（论文推荐 β=2）
        lw_weight0: 候选项权重（通常=1）
    """
    device = outputs.device
    onezero = (partialY > 0).float().to(device)
    counter  = 1 - onezero

    # 数值稳定的 sigmoid loss（避免 exp overflow）
    sig_loss1 = torch.where(
        outputs >= 0,
        torch.exp(-outputs) / (1 + torch.exp(-outputs)),
        1 / (1 + torch.exp(outputs))
    )
    sig_loss2 = torch.where(
        outputs > 0,
        1 / (1 + torch.exp(-outputs)),
        torch.exp(outputs) / (1 + torch.exp(outputs))
    )

    conf = confidence[index]
    l1 = conf * onezero  * sig_loss1
    l2 = conf * counter  * sig_loss2

    loss = lw_weight0 * l1.sum() / outputs.size(0) + \
           lw_weight  * l2.sum() / outputs.size(0)
    return loss


class LWSLoss(nn.Module):
    """
    LWS 训练封装：维护置信度矩阵并提供更新接口。

    Args:
        n_samples:      训练集大小
        n_classes:      类别数
        partial_labels: (N, C) 初始候选标签矩阵（0/1）
        lw_weight:      非候选项权重 β（默认 2.0，论文推荐值）
        lw_weight0:     候选项权重（默认 1.0）
    """

    def __init__(self, n_samples: int, n_classes: int,
                 partial_labels: torch.Tensor,
                 lw_weight: float = 2.0,
                 lw_weight0: float = 1.0):
        super().__init__()
        self.lw_weight  = lw_weight
        self.lw_weight0 = lw_weight0

        pl = (partial_labels > 0).float()
        # 置信度初始化：全类均匀分布（1/C），而非只在候选集内）
        # 这样 l2（非候选项惩罚）才能非零，避免 loss 崩溃
        n_classes_f = float(n_classes)
        conf = torch.ones_like(pl) / n_classes_f
        self.register_buffer('confidence', conf)
        self.register_buffer('partial_labels', pl)

    def forward(self, logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return lws_loss(logits, self.partial_labels[index],
                        self.confidence, index,
                        self.lw_weight, self.lw_weight0)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, index: torch.Tensor):
        """
        用当前模型输出更新置信度。
        候选标签内：按 softmax 归一化（学习真标签方向）
        非候选标签：保留 softmax 值（让 l2 持续惩罚）
        """
        probs = torch.softmax(logits, dim=1)
        pl    = self.partial_labels[index]
        # 候选集内归一化
        cand     = probs * pl
        cand_sum = cand.sum(dim=1, keepdim=True).clamp(min=1e-9)
        cand_norm = cand / cand_sum
        # 非候选：直接用 softmax 值（幅度小，持续提供惩罚信号）
        non_cand  = probs * (1 - pl)
        self.confidence[index] = cand_norm + non_cand
