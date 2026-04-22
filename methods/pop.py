"""
POP: Progressive Purification for Instance-Dependent Partial Label Learning.
来源：Lv et al., ICML 2023. 官方仓库 https://github.com/palm-ml/POP

核心思想：
    在 PRODEN 置信度更新的基础上，增加渐进式标签净化：
    1. 维护最近 rollWindow 个 epoch 的置信度滚动平均
    2. 每隔 rollWindow 个 epoch，对置信度归一化后低于阈值 theta 的候选标签置 0
    3. 若净化量很小（标签已稳定），则自动提高阈值 theta（inc 控制增幅）
    4. theta 上限 0.4，避免过度净化

官方用 PRODEN loss 作为底层损失，本版本保持一致。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class POPLoss(nn.Module):
    """
    POP = PRODEN + Progressive Purification

    Args:
        n_samples:      训练集大小
        n_classes:      类别数
        partial_labels: (N, C) 初始候选标签矩阵（0/1 整数）
        roll_window:    滚动窗口大小（官方默认 5）
        theta:          初始净化阈值（官方默认 1e-3）
        inc:            阈值增幅系数（官方默认 1e-3）
        warmup_epochs:  前 N epoch 不做净化（官方默认 20）
    """

    def __init__(self, n_samples: int, n_classes: int,
                 partial_labels: torch.Tensor,
                 roll_window: int = 5,
                 theta: float = 1e-3,
                 inc: float = 1e-3,
                 warmup_epochs: int = 20):
        super().__init__()
        self.roll_window    = roll_window
        self.theta          = theta
        self.inc            = inc
        self.warmup_epochs  = warmup_epochs
        self.n_samples      = n_samples
        self.n_classes      = n_classes

        pl = (partial_labels > 0).float()
        # 置信度初始化：候选集内均匀（与 PRODEN 一致）
        conf = pl / pl.sum(dim=1, keepdim=True).clamp(min=1)

        self.register_buffer('confidence',       conf.clone())         # (N, C) 动态置信度
        self.register_buffer('correction_mask',  pl.clone())           # (N, C) 净化后的候选集 mask
        self.register_buffer('ori_partial',      pl.clone())           # (N, C) 原始候选集（不变）
        # 滚动记录窗口
        self.register_buffer('f_record', torch.zeros(roll_window, n_samples, n_classes))
        self._ptr = 0  # 当前写入位置

    def forward(self, logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        """PRODEN loss（CE 加权置信度）"""
        log_sm = F.log_softmax(logits, dim=1)
        loss   = -(self.confidence[index] * log_sm).sum(dim=1).mean()
        return loss

    @torch.no_grad()
    def update(self, logits: torch.Tensor, index: torch.Tensor):
        """
        官方逻辑：
        1. 用当前 batch 的模型输出更新置信度（在净化后候选集内归一化）
        2. 将新置信度写入滚动窗口
        """
        probs    = F.softmax(logits, dim=1)
        weighted = probs * self.correction_mask[index]
        norm     = weighted.sum(dim=1, keepdim=True).clamp(min=1e-9)
        new_conf = weighted / norm
        self.confidence[index] = new_conf

    @torch.no_grad()
    def end_of_epoch(self, epoch: int):
        """
        每个 epoch 结束时调用：
        1. 把当前 epoch 的置信度写入滚动窗口
        2. 若达到净化条件，执行渐进式净化
        """
        # 写入滚动窗口
        self.f_record[self._ptr] = self.confidence.clone()
        self._ptr = (self._ptr + 1) % self.roll_window

        # warmup 期间不净化
        if epoch < self.warmup_epochs:
            return

        # 每 roll_window 个 epoch 净化一次
        if epoch % self.roll_window != 0:
            return

        # 滚动均值
        temp = self.f_record.mean(dim=0)                              # (N, C)
        row_max = temp.max(dim=1, keepdim=True)[0].clamp(min=1e-9)
        temp_norm = temp / row_max                                    # 相对于最高概率归一化

        pre_mask = self.correction_mask.clone()
        # 低于阈值的候选标签置 0（同时保持原始约束：只在 ori_partial 内操作）
        self.correction_mask[temp_norm < self.theta] = 0
        self.correction_mask = self.correction_mask * self.ori_partial

        # 防止所有候选标签被清空（保留至少 1 个）
        empty = self.correction_mask.sum(dim=1) == 0
        if empty.any():
            self.correction_mask[empty] = self.ori_partial[empty]

        # 更新置信度（在新的净化 mask 内重新归一化）
        new_conf = self.confidence * self.correction_mask
        norm = new_conf.sum(dim=1, keepdim=True).clamp(min=1e-9)
        self.confidence = new_conf / norm

        # 渐进提高阈值（若净化量很小则标签已稳定）
        changed = (pre_mask != self.correction_mask).sum().item()
        if self.theta < 0.4:
            if changed < 0.0001 * self.n_samples * self.n_classes:
                self.theta *= (1 + self.inc)
