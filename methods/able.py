"""
ABLE: Ambiguity-guided contrastive LEarning for partial label learning.
来源：Liu et al., "Ambiguity-Induced Contrastive Learning for Semi-Supervised
      Combination Lock Partial Label Learning", ECCV 2022.

核心思想：
    1. 对比学习：共享候选标签的样本对作为正样本对，拉近其表示
    2. 标签消歧：用对比学习得到的表示更新标签置信度（类似 PRODEN）

    对比损失（MoCo 风格）：
        正样本对：共享至少一个候选标签的两个样本
        负样本：队列中的其他样本

    消歧损失：CC loss（按置信度加权）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ABLELoss(nn.Module):
    """
    Args:
        feat_dim:    特征维度
        num_samples: 训练集样本数
        num_classes: 类别数
        partial_labels: (N, C) 候选标签矩阵
        queue_size:  对比学习队列大小
        temperature: 对比损失温度参数
        momentum:    momentum encoder 更新系数
    """

    def __init__(self, feat_dim: int, num_samples: int, num_classes: int,
                 partial_labels: torch.Tensor,
                 queue_size: int = 256,
                 temperature: float = 0.07,
                 momentum: float = 0.999):
        super().__init__()
        self.temperature = temperature
        self.momentum    = momentum
        self.queue_size  = queue_size

        # 置信度矩阵（与 PRODEN 相同初始化）
        W = partial_labels.float().clone()
        W = W / W.sum(dim=1, keepdim=True).clamp(min=1e-9)
        self.register_buffer('W', W)
        self.register_buffer('partial_labels', partial_labels.float())

        # 对比学习队列
        queue = F.normalize(torch.randn(feat_dim, queue_size), dim=0)
        self.register_buffer('queue', queue)
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

    # ── 对比损失 ──────────────────────────────────────────

    def contrastive_loss(self, q: torch.Tensor, k: torch.Tensor,
                         partial_labels_batch: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q: (B, D) query 特征（已归一化）
            k: (B, D) key 特征（已归一化，来自 momentum encoder）
            partial_labels_batch: (B, C) 当前 batch 候选标签
        """
        B = q.size(0)

        # 正样本相似度：同 batch 内共享候选标签的对
        # label_overlap[i,j] = 1 表示 i 和 j 共享至少一个候选标签
        label_overlap = (partial_labels_batch @ partial_labels_batch.T) > 0  # (B, B)
        label_overlap.fill_diagonal_(False)

        # q 与队列的相似度（负样本）
        neg_sim = q @ self.queue.clone().detach()   # (B, queue_size)

        total_loss = torch.tensor(0.0, device=q.device)
        count = 0

        for i in range(B):
            pos_idx = label_overlap[i].nonzero(as_tuple=True)[0]
            if len(pos_idx) == 0:
                continue
            # 正样本相似度
            pos_sim = (q[i] * k[pos_idx]).sum(dim=1) / self.temperature  # (#pos,)
            # 负样本相似度
            neg = neg_sim[i] / self.temperature   # (queue_size,)

            for ps in pos_sim:
                logits = torch.cat([ps.unsqueeze(0), neg])
                label  = torch.zeros(1, dtype=torch.long, device=q.device)
                total_loss += F.cross_entropy(logits.unsqueeze(0), label)
                count += 1

        return total_loss / max(count, 1)

    # ── 消歧损失（CC loss）────────────────────────────────

    def disambiguation_loss(self, logits: torch.Tensor,
                            indices: torch.Tensor) -> torch.Tensor:
        log_probs    = F.log_softmax(logits, dim=1)
        probs        = log_probs.exp()
        w            = self.W[indices]
        masked_probs = probs * self.partial_labels[indices]
        weights      = masked_probs / masked_probs.sum(dim=1, keepdim=True).clamp(min=1e-9)
        loss = -(weights.detach() * log_probs * self.partial_labels[indices]).sum(dim=1)
        return loss.mean()

    # ── 队列更新 ──────────────────────────────────────────

    @torch.no_grad()
    def enqueue(self, keys: torch.Tensor):
        B = keys.size(0)
        ptr = int(self.queue_ptr)
        # 循环覆盖
        if ptr + B <= self.queue_size:
            self.queue[:, ptr:ptr + B] = keys.T
        else:
            tail = self.queue_size - ptr
            self.queue[:, ptr:] = keys[:tail].T
            self.queue[:, :B - tail] = keys[tail:].T
        self.queue_ptr[0] = (ptr + B) % self.queue_size

    # ── 置信度更新 ────────────────────────────────────────

    @torch.no_grad()
    def update_weights(self, logits: torch.Tensor, indices: torch.Tensor):
        probs = F.softmax(logits, dim=1)
        w     = self.W[indices] * probs * self.partial_labels[indices]
        w     = w / w.sum(dim=1, keepdim=True).clamp(min=1e-9)
        self.W[indices] = w
