"""
PiCO: Contrastive Label Disambiguation for Partial Label Learning.
来源：Wang et al., ICLR 2022. 官方仓库 https://github.com/hbzju/PiCO

核心思想：
    1. partial_loss：RC-style 分类损失，置信度用 EMA 动态更新
       - 置信度更新：(temp_un_conf * batchY).argmax → one-hot → EMA 融合
    2. SupConLoss：以伪标签为监督信号的对比损失
       - 同一伪标签的样本互为正对
    3. MoCo 风格 momentum encoder + 特征队列

适配说明（相对官方）：
    - 官方用 TwoCropTransform（两个增强视图）；
      本版本用同一批图像经 backbone 输出一个 query，
      用 momentum encoder 输出一个 key，与队列做对比。
    - 特征投影头：官方用 2 层 MLP，本版本与 CAD 保持一致。
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 官方损失函数（直接移植）────────────────────────────────────────

class PartialLoss(nn.Module):
    """
    官方 utils/utils_loss.py: partial_loss

    confidence 用 EMA 更新，ema_m 从 conf_ema_range 线性插值。
    """

    def __init__(self, partial_labels: torch.Tensor,
                 conf_ema_m: float = 0.99):
        super().__init__()
        pl = (partial_labels > 0).float()
        # 初始置信度：候选集内均匀
        conf = pl / pl.sum(dim=1, keepdim=True).clamp(min=1)
        self.register_buffer('confidence',    conf)
        self.register_buffer('partial_labels', pl)
        self.conf_ema_m = conf_ema_m

    def forward(self, logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        log_sm = F.log_softmax(logits, dim=1)
        loss   = -(self.confidence[index] * log_sm).sum(dim=1).mean()
        return loss

    @torch.no_grad()
    def update(self, logits: torch.Tensor, index: torch.Tensor):
        """
        官方 confidence_update：
        pseudo = argmax(confidence * partialY) → one-hot
        new_conf = ema_m * old_conf + (1 - ema_m) * pseudo
        """
        pl   = self.partial_labels[index]
        conf = self.confidence[index]
        pred = (conf * pl).argmax(dim=1)
        pseudo = F.one_hot(pred, pl.size(1)).float()
        self.confidence[index] = (
            self.conf_ema_m * conf + (1 - self.conf_ema_m) * pseudo
        )


class SupConLoss(nn.Module):
    """
    官方 utils/utils_loss.py: SupConLoss（直接移植）

    mask=None 时退化为 MoCo 无监督对比损失（warmup 阶段使用）。
    """

    def __init__(self, temperature: float = 0.07,
                 base_temperature: float = 0.07):
        super().__init__()
        self.temperature      = temperature
        self.base_temperature = base_temperature

    def forward(self, features: torch.Tensor,
                mask: torch.Tensor = None,
                batch_size: int = -1) -> torch.Tensor:
        device = features.device

        if mask is not None:
            # SupCon（有伪标签监督）
            mask = mask.float().to(device)
            anchor_dot = torch.div(
                torch.matmul(features[:batch_size], features.T),
                self.temperature
            )
            logits_max, _ = torch.max(anchor_dot, dim=1, keepdim=True)
            logits = anchor_dot - logits_max.detach()

            logits_mask = torch.scatter(
                torch.ones_like(mask), 1,
                torch.arange(batch_size, device=device).view(-1, 1), 0
            )
            mask = mask * logits_mask
            exp_logits = torch.exp(logits) * logits_mask
            log_prob   = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
            mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1).clamp(min=1)
            loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
            return loss.mean()
        else:
            # MoCo 无监督（warmup）
            q     = features[:batch_size]
            k     = features[batch_size:batch_size * 2]
            queue = features[batch_size * 2:]
            k, queue = k.detach(), queue.detach()
            l_pos = torch.einsum('nc,nc->n', q, k).unsqueeze(-1)
            l_neg = torch.einsum('nc,kc->nk', q, queue)
            logits = torch.cat([l_pos, l_neg], dim=1) / self.temperature
            labels = torch.zeros(batch_size, dtype=torch.long, device=device)
            return F.cross_entropy(logits, labels)


# ── PiCO 封装 ─────────────────────────────────────────────────────

class PiCO(nn.Module):
    """
    PiCO 完整框架（MoCo 风格，适配 ViT backbone）。

    Args:
        backbone, classifier: student 编码器 + 分类头
        feat_dim:    backbone 输出维度
        num_classes: 类别数
        partial_labels: (N, C) 初始候选标签
        queue_size:  对比队列大小（官方默认 8192，医学数据集较小用 512）
        momentum:    EMA 系数（官方 0.999）
        temperature: 对比损失温度（官方 0.07）
        proto_weight: 对比损失权重（官方 0.5）
        warmup_epochs: 前 N epoch 只用 partial_loss（MoCo 无监督）
    """

    def __init__(self, backbone: nn.Module, classifier: nn.Module,
                 feat_dim: int, num_classes: int,
                 partial_labels: torch.Tensor,
                 queue_size: int = 512,
                 momentum: float = 0.999,
                 temperature: float = 0.07,
                 proto_weight: float = 0.5,
                 warmup_epochs: int = 10):
        super().__init__()
        self.backbone    = backbone
        self.classifier  = classifier
        self.momentum    = momentum
        self.proto_weight = proto_weight
        self.warmup_epochs = warmup_epochs
        self.num_classes = num_classes

        # momentum encoder
        self.backbone_k   = copy.deepcopy(backbone)
        self.classifier_k = copy.deepcopy(classifier)
        for p in list(self.backbone_k.parameters()) + list(self.classifier_k.parameters()):
            p.requires_grad_(False)

        # 128-d projection head
        proj_dim = 128
        self.proj   = nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.ReLU(),
                                    nn.Linear(feat_dim, proj_dim))
        self.proj_k = copy.deepcopy(self.proj)
        for p in self.proj_k.parameters():
            p.requires_grad_(False)

        # 特征队列
        self.queue_size = queue_size
        self.register_buffer('queue',     F.normalize(torch.randn(proj_dim, queue_size), dim=0))
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))
        # 伪标签队列（用于 SupCon mask）
        self.register_buffer('queue_labels', torch.zeros(queue_size, dtype=torch.long))

        # 损失函数
        self.partial_loss = PartialLoss(partial_labels)
        self.sup_con_loss = SupConLoss(temperature=temperature)

    @torch.no_grad()
    def _dequeue_enqueue(self, keys: torch.Tensor, labels: torch.Tensor):
        B   = keys.size(0)
        ptr = int(self.queue_ptr)
        end = ptr + B
        if end <= self.queue_size:
            self.queue[:, ptr:end]     = keys.T
            self.queue_labels[ptr:end] = labels
        else:
            tail = self.queue_size - ptr
            self.queue[:, ptr:]       = keys[:tail].T
            self.queue[:, :B - tail]  = keys[tail:].T
            self.queue_labels[ptr:]   = labels[:tail]
            self.queue_labels[:B-tail] = labels[tail:]
        self.queue_ptr[0] = end % self.queue_size

    @torch.no_grad()
    def update_momentum(self):
        for s, t in zip(self.backbone.parameters(), self.backbone_k.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * s.data
        for s, t in zip(self.classifier.parameters(), self.classifier_k.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * s.data
        for s, t in zip(self.proj.parameters(), self.proj_k.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * s.data

    def forward(self, x: torch.Tensor):
        return self.classifier(self.backbone(x))

    def compute_loss(self, x: torch.Tensor,
                     partial: torch.Tensor,
                     index: torch.Tensor,
                     epoch: int) -> torch.Tensor:
        """
        Args:
            x:       (B, C, H, W)
            partial: (B, num_classes) 候选标签
            index:   (B,) 样本索引
            epoch:   当前 epoch（决定是否启用 SupCon）
        """
        B = x.size(0)

        # ── Student 前向 ──
        feat_q  = self.backbone(x)
        logits  = self.classifier(feat_q)
        proj_q  = F.normalize(self.proj(feat_q), dim=1)

        # ── Momentum key ──
        with torch.no_grad():
            self.backbone_k.eval()
            feat_k  = self.backbone_k(x)
            proj_k  = F.normalize(self.proj_k(feat_k), dim=1)

        # ── 分类损失 ──
        loss_cls = self.partial_loss(logits, index)

        # ── 伪标签（从 confidence 取 argmax，在候选集内）──
        with torch.no_grad():
            conf = self.partial_loss.confidence[index]
            pl   = self.partial_loss.partial_labels[index]
            pseudo_labels = (conf * pl).argmax(dim=1)   # (B,)

        # ── 对比损失 ──
        if epoch >= self.warmup_epochs:
            # SupCon：同伪标签为正对
            all_feats  = torch.cat([proj_q, proj_k, self.queue.T.detach()], dim=0)
            all_labels = torch.cat([pseudo_labels, pseudo_labels,
                                    self.queue_labels.detach()])
            mask = torch.eq(pseudo_labels.view(-1, 1),
                            all_labels.view(1, -1)).float()
            loss_con = self.sup_con_loss(all_feats, mask=mask, batch_size=B)
        else:
            # MoCo warmup
            all_feats = torch.cat([proj_q, proj_k, self.queue.T.detach()], dim=0)
            loss_con  = self.sup_con_loss(all_feats, mask=None, batch_size=B)

        # 更新队列 + 置信度
        self._dequeue_enqueue(proj_k.detach(), pseudo_labels.detach())
        self.partial_loss.update(logits.detach(), index)

        return loss_cls + self.proto_weight * loss_con
