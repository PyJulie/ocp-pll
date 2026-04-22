"""
DIRK: Distilling Reliable Knowledge for Instance-Dependent Partial Label Learning.
来源：Wu et al., AAAI 2024. 参考官方实现 https://github.com/wu-dd/DIRK

核心思想：
    1. Teacher（EMA 模型）对每个样本生成矫正的软标签 rec_conf：
       - 非候选标签的置信度置 0
       - 候选标签内按 teacher 预测概率重新归一化
    2. Student 最小化与矫正软标签之间的交叉熵：
       L = -sum_j rec_conf_j * log p_j
    3. Teacher 通过 EMA 更新（momentum=0.99）

与我之前实现的区别：
    - 不分 candidate/non-candidate 两项加权，而是统一用软标签 CE
    - momentum 0.99（而非 0.999），teacher 更新更快
    - 不需要 warmup 切换 loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy


def get_corrected_conf(teacher_probs: torch.Tensor,
                       partial_labels: torch.Tensor) -> torch.Tensor:
    """
    生成矫正软标签 rec_conf：
    - 非候选标签概率置 0
    - 候选标签内重新归一化

    Args:
        teacher_probs:  (B, C) teacher softmax 输出
        partial_labels: (B, C) 0/1 候选标签矩阵
    Returns:
        rec_conf: (B, C) 矫正后的软标签，行和为 1
    """
    rec_conf = teacher_probs * partial_labels
    rec_conf = rec_conf / rec_conf.sum(dim=1, keepdim=True).clamp(min=1e-9)
    return rec_conf


class DIRKLoss(nn.Module):
    """
    Args:
        backbone:    student backbone
        classifier:  student 分类头
        num_classes: 类别数
        momentum:    EMA 系数（原始实现默认 0.99）
    """

    def __init__(self, backbone: nn.Module, classifier: nn.Module,
                 num_classes: int, momentum: float = 0.99):
        super().__init__()
        self.momentum    = momentum
        self.num_classes = num_classes

        # teacher：student 的 EMA 副本，不参与梯度
        self.teacher_backbone   = copy.deepcopy(backbone)
        self.teacher_classifier = copy.deepcopy(classifier)
        for p in list(self.teacher_backbone.parameters()) + \
                 list(self.teacher_classifier.parameters()):
            p.requires_grad_(False)

    @torch.no_grad()
    def update_teacher(self, backbone: nn.Module, classifier: nn.Module):
        """EMA 更新 teacher。每个 batch 结束后调用。"""
        for t, s in zip(self.teacher_backbone.parameters(), backbone.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * s.data
        for t, s in zip(self.teacher_classifier.parameters(), classifier.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * s.data

    @torch.no_grad()
    def get_teacher_logits(self, x: torch.Tensor) -> torch.Tensor:
        self.teacher_backbone.eval()
        self.teacher_classifier.eval()
        return self.teacher_classifier(self.teacher_backbone(x))

    def forward(self, student_logits: torch.Tensor,
                teacher_logits: torch.Tensor,
                partial_labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            student_logits: (B, C)
            teacher_logits: (B, C) 已 detach
            partial_labels: (B, C) 0/1
        """
        # 生成矫正软标签
        teacher_probs = F.softmax(teacher_logits, dim=1)
        rec_conf = get_corrected_conf(teacher_probs, partial_labels)  # (B, C)

        # CE(student, rec_conf)
        log_probs = F.log_softmax(student_logits, dim=1)
        loss = -(rec_conf.detach() * log_probs).sum(dim=1)
        return loss.mean()
