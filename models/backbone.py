"""
统一的 backbone 构建接口，所有 PLL 方法共用。
输出：(encoder, feature_dim)
    encoder: 去掉分类头的特征提取器
    feature_dim: 特征维度
"""

import torch
import torch.nn as nn


def build_backbone(name='retfound', retfound_path=None, checkpoint_path=None,
                   device='cuda'):
    if name == 'retfound':
        return _build_retfound(retfound_path, checkpoint_path, device)
    elif name == 'panderm':
        return _build_panderm(checkpoint_path, device)
    elif name == 'resnet18':
        return _build_resnet18(device)
    elif name == 'resnet50':
        return _build_resnet50(device)
    elif name == 'raddino':
        return _build_raddino(checkpoint_path, device)
    elif name == 'uni':
        return _build_uni(checkpoint_path, device)
    else:
        raise ValueError(f'Unknown backbone: {name}')


def _build_resnet18(device):
    from torchvision.models import resnet18, ResNet18_Weights
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    feat_dim = model.fc.in_features   # 512
    model.fc = nn.Identity()
    return model.to(device), feat_dim


def _build_resnet50(device):
    from torchvision.models import resnet50, ResNet50_Weights
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    feat_dim = model.fc.in_features   # 2048
    model.fc = nn.Identity()
    return model.to(device), feat_dim


def _build_panderm(checkpoint_path, device):
    import timm

    model = timm.create_model(
        'vit_base_patch16_224',
        pretrained=False,
        img_size=224,
        num_classes=0,
        init_values=1e-4,
    )

    raw_sd = torch.load(checkpoint_path, map_location='cpu')
    new_sd = {}
    for k, v in raw_sd.items():
        # gamma_1 / gamma_2 → ls1.gamma / ls2.gamma
        if '.gamma_1' in k:
            new_sd[k.replace('.gamma_1', '.ls1.gamma')] = v
        elif '.gamma_2' in k:
            new_sd[k.replace('.gamma_2', '.ls2.gamma')] = v
        elif '.attn.q_bias' in k or '.attn.v_bias' in k:
            pass  # handled below
        else:
            new_sd[k] = v

    # reconstruct qkv.bias = [q_bias, zeros, v_bias] for each block
    for k, v in raw_sd.items():
        if '.attn.q_bias' in k:
            prefix = k.replace('.attn.q_bias', '')
            q_bias = v
            v_bias = raw_sd[prefix + '.attn.v_bias']
            k_bias = torch.zeros_like(q_bias)
            new_sd[prefix + '.attn.qkv.bias'] = torch.cat([q_bias, k_bias, v_bias])

    msg = model.load_state_dict(new_sd, strict=False)
    if msg.missing_keys:
        print(f'[PanDerm] missing: {msg.missing_keys}')
    if msg.unexpected_keys:
        print(f'[PanDerm] unexpected: {msg.unexpected_keys}')

    feat_dim = model.num_features  # 768
    return model.to(device), feat_dim


def _build_uni(checkpoint_path, device):
    """UNI: 病理学基础模型 (DINOv2 ViT-L/16, dim=1024)。
    权重来自 HuggingFace: MahmoodLab/UNI
    """
    import timm

    model = timm.create_model(
        'vit_large_patch16_224',
        pretrained=False,
        img_size=224,
        patch_size=16,
        init_values=1e-5,
        num_classes=0,
        dynamic_img_size=True,
    )

    raw_sd = torch.load(checkpoint_path, map_location='cpu')
    msg = model.load_state_dict(raw_sd, strict=False)
    if msg.missing_keys:
        print(f'[UNI] missing: {msg.missing_keys}')
    if msg.unexpected_keys:
        print(f'[UNI] unexpected: {msg.unexpected_keys}')

    feat_dim = model.num_features  # 1024
    return model.to(device), feat_dim


def _build_raddino(checkpoint_path, device):
    """RAD-DINO: Microsoft 胸部 X 光基础模型 (DINOv2 ViT-B/14, dim=768)。
    权重来自 HuggingFace: microsoft/rad-dino
    """
    import timm

    model = timm.create_model(
        'vit_base_patch14_dinov2.lvd142m',
        pretrained=False,
        img_size=518,
        num_classes=0,
    )

    raw_sd = torch.load(checkpoint_path, map_location='cpu')
    msg = model.load_state_dict(raw_sd, strict=False)
    if msg.missing_keys:
        print(f'[RAD-DINO] missing: {msg.missing_keys}')
    if msg.unexpected_keys:
        print(f'[RAD-DINO] unexpected: {msg.unexpected_keys}')

    feat_dim = model.num_features  # 768
    return model.to(device), feat_dim


def _build_retfound(retfound_path, checkpoint_path, device):
    import timm

    model = timm.create_model(
        'vit_large_patch14_dinov2.lvd142m',
        pretrained=False,
        img_size=224,
        num_classes=0,   # 不要分类头，输出特征
    )
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint['teacher']
    state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
    state_dict.pop('pos_embed', None)
    model.load_state_dict(state_dict, strict=False)

    feat_dim = model.num_features   # 1024
    return model.to(device), feat_dim
