"""
医学图像 ID-PLL 实验数据集。

支持五种数据集：
  - Messidor-2（DR 分级，5类有序）
  - PAPILA（青光眼分级，3类有序）
  - Glaucoma_fundus（青光眼分级，3类有序；样本量更大）
  - APTOS2019（DR 分级，5类有序；来自 Kaggle APTOS 2019 竞赛）
  - MMAC（近视黄斑病变分级，5类有序；来自 MMAC2023 竞赛）

均采用 ImageFolder 风格预分 train/val/test 文件夹，
通过 FolderDataset 统一加载。
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# ── Messidor-2 配置 ───────────────────────────────────────────────
# 5个原始文件夹 → 5个序数类别（保持原始粒度）
MESSIDOR2_FOLDER_TO_LABEL = {
    'anodr':            0,  # No DR
    'bmilddr':          1,  # Mild DR
    'cmoderatedr':      2,  # Moderate DR
    'dseveredr':        3,  # Severe DR
    'eproliferativedr': 4,  # Proliferative DR
}
MESSIDOR2_CLASS_NAMES = ['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']

# ── PAPILA 配置 ───────────────────────────────────────────────────
PAPILA_FOLDER_TO_LABEL = {
    'anormal':          0,  # Normal
    'bsuspectglaucoma': 1,  # Suspect Glaucoma
    'cglaucoma':        2,  # Glaucoma
}
PAPILA_CLASS_NAMES = ['Normal', 'Suspect Glaucoma', 'Glaucoma']

# ── Glaucoma_fundus 配置 ──────────────────────────────────────────
# Train: 440 / 161 / 260 = 861   Val: 111 / 41 / 66 = 218
# Test:  237 /  87 / 141 = 465   Total: 1544
GLAUCOMA_FUNDUS_FOLDER_TO_LABEL = {
    'anormal_control':   0,  # Normal control
    'bearly_glaucoma':   1,  # Early glaucoma
    'cadvanced_glaucoma':2,  # Advanced glaucoma
}
GLAUCOMA_FUNDUS_CLASS_NAMES = ['Normal', 'Early Glaucoma', 'Advanced Glaucoma']

# ── MMAC 配置 ─────────────────────────────────────────────────────
# Train: 323/330/179/48/34=914  Val: 81/82/45/12/9=229
# Test:  80/78/65/12/13=248     Total: 1391
# 5类有序近视黄斑病变分级（MMAC2023 竞赛，原 validation 作为 test）
MMAC_FOLDER_TO_LABEL = {
    'anormal':          0,  # No myopic maculopathy
    'btessellated':     1,  # Tessellated fundus
    'cdiffuse_atrophy': 2,  # Diffuse chorioretinal atrophy
    'dpatch_atrophy':   3,  # Patchy chorioretinal atrophy
    'emacular_atrophy': 4,  # Macular atrophy
}
MMAC_CLASS_NAMES = ['Normal', 'Tessellated', 'Diffuse Atrophy', 'Patch Atrophy', 'Macular Atrophy']

# ── APTOS2019 配置 ────────────────────────────────────────────────
# Train: 1010/207/559/108/164=2048  Val: 253/52/140/27/42=514
# Test:  542/111/300/58/89=1100     Total: 3662
# 文件夹命名与 MESSIDOR2 相同，5类有序 DR 分级
APTOS2019_FOLDER_TO_LABEL = {
    'anodr':            0,  # No DR
    'bmilddr':          1,  # Mild DR
    'cmoderatedr':      2,  # Moderate DR
    'dseveredr':        3,  # Severe DR
    'eproliferativedr': 4,  # Proliferative DR
}
APTOS2019_CLASS_NAMES = ['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']

# ── DRTiD 配置 ────────────────────────────────────────────────────
# 真实世界 DR 分级数据集，含真实标注噪声
# Train: ~800  Val: ~200  Test: 550  Total: ~1550
# 5类有序 DR 分级，文件夹命名与 APTOS2019 相同
DRTID_FOLDER_TO_LABEL = {
    'anodr':            0,  # No DR
    'bmilddr':          1,  # Mild DR
    'cmoderatedr':      2,  # Moderate DR
    'dseveredr':        3,  # Severe DR
    'eproliferativedr': 4,  # Proliferative DR
}
DRTID_CLASS_NAMES = ['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']

# ── COVIDGR 配置 ──────────────────────────────────────────────────
# COVID-19 胸部 X 光严重程度分级，4类有序（来自 COVIDGR 数据集）
# Hospital San Cecilio, Granada, Spain
# 4类有序：Normal-PCR+ / Mild / Moderate / Severe
COVIDGR_FOLDER_TO_LABEL = {
    'anormal_pcrneg': 0,  # Normal (PCR-)
    'bnormal_pcrpos': 1,  # Normal (PCR+, radiologically normal)
    'cmild':          2,  # Mild
    'dmoderate':      3,  # Moderate
    'esevere':        4,  # Severe
}
COVIDGR_CLASS_NAMES = ['Normal-PCR−', 'Normal-PCR+', 'Mild', 'Moderate', 'Severe']

# ── Knee OA 配置 ─────────────────────────────────────────────────
# 膝关节骨性关节炎 Kellgren-Lawrence 分级，5类有序
# Train: 5778  Val: 826  Test: 1656  Total: 8260
# 文件夹名即类别编号 0-4
KNEEOA_FOLDER_TO_LABEL = {
    '0': 0,  # Normal
    '1': 1,  # Doubtful
    '2': 2,  # Mild
    '3': 3,  # Moderate
    '4': 4,  # Severe
}
KNEEOA_CLASS_NAMES = ['Normal', 'Doubtful', 'Mild', 'Moderate', 'Severe']

# ── SICAPv2 配置 ─────────────────────────────────────────────────
# 前列腺癌组织病理学 Gleason 分级，4类有序
# NC (Non-Cancerous) → GG3 → GG4 → GG5
# 标签由 mask 多数投票得到（xlsx 中 NC/G3/G4/G5 列取 argmax）
# 使用固定 test set + Val1 fold 作为 val
SICAPV2_CLASS_NAMES = ['NC', 'GG3', 'GG4', 'GG5']

# ── BreastIDC 配置 ───────────────────────────────────────────────
# 乳腺癌浸润性导管癌组织学分级，3类有序
# Case-level split（同一 case 不同放大倍率在同一 split）
# Train: 524  Val: 163  Test: 235  Total: 922
BREASTIDC_FOLDER_TO_LABEL = {
    'agrade1': 0,  # Grade 1 (well differentiated)
    'bgrade2': 1,  # Grade 2 (moderately differentiated)
    'cgrade3': 2,  # Grade 3 (poorly differentiated)
}
BREASTIDC_CLASS_NAMES = ['Grade 1', 'Grade 2', 'Grade 3']

# ── ACNE04 配置 ───────────────────────────────────────────────────
# 痤疮严重程度分级，4类有序（来自 ACNE04 数据集）
# 使用 txt-based 5-fold CV 划分，默认 fold 0
# Train: ~1165  Test: ~292  Total: 1457
ACNE04_CLASS_NAMES = ['Level 0', 'Level 1', 'Level 2', 'Level 3']

# ── 旧代码兼容 ────────────────────────────────────────────────────
LABEL_MAP_3CLASS = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2}
CLASS_NAMES = MESSIDOR2_CLASS_NAMES


def get_transforms(split='train', img_size=224):
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


class FolderDataset(Dataset):
    """
    通用 ImageFolder 风格数据集，支持类别合并映射。

    目录结构：
        root/
          train/  class_a/  class_b/  ...
          val/    ...
          test/   ...

    Args:
        root:            数据集根目录（含 train/val/test 子目录）
        folder_to_label: dict，文件夹名 → 整数标签（支持多个文件夹映射到同一类）
        split:           'train' | 'val' | 'test' | 'all'
        transform:       图像变换
        partial_labels:  (N, C) 候选标签矩阵（可选，仅 train split 使用）
    """

    def __init__(self, root, folder_to_label, split='train',
                 transform=None, partial_labels=None):
        self.root  = root
        self.split = split
        self.folder_to_label = folder_to_label

        use_splits = ['train', 'val', 'test'] if split == 'all' else [split]

        paths, labels = [], []
        for sp in use_splits:
            for folder_name, label in sorted(folder_to_label.items()):
                folder = os.path.join(root, sp, folder_name)
                if not os.path.isdir(folder):
                    continue
                for fn in sorted(os.listdir(folder)):
                    if fn.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        paths.append(os.path.join(folder, fn))
                        labels.append(label)

        self.paths  = paths
        self.labels = np.array(labels, dtype=np.int64)

        # partial_labels 可能是全量数组（train+val+test），只取前 N 行对齐 train split
        if partial_labels is not None:
            self.partial_labels = np.asarray(partial_labels)[:len(paths)]
        else:
            self.partial_labels = None
        self.transform = transform or get_transforms(split)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert('RGB')
        image = self.transform(image)
        label = int(self.labels[idx])
        if self.partial_labels is not None:
            return image, label, self.partial_labels[idx]
        return image, label

    def get_class_counts(self):
        unique, counts = np.unique(self.labels, return_counts=True)
        return {int(u): int(c) for u, c in zip(unique, counts)}


def get_messidor2_dataset(root, split='train', transform=None, partial_labels=None):
    """创建 Messidor-2 FolderDataset（5类→3类合并）。"""
    return FolderDataset(root, MESSIDOR2_FOLDER_TO_LABEL, split, transform, partial_labels)


def get_papila_dataset(root, split='train', transform=None, partial_labels=None):
    """创建 PAPILA FolderDataset（3类序数）。"""
    return FolderDataset(root, PAPILA_FOLDER_TO_LABEL, split, transform, partial_labels)


def get_glaucoma_fundus_dataset(root, split='train', transform=None, partial_labels=None):
    """创建 Glaucoma_fundus FolderDataset（3类序数：正常→早期→进展）。"""
    return FolderDataset(root, GLAUCOMA_FUNDUS_FOLDER_TO_LABEL, split, transform, partial_labels)


def get_aptos2019_dataset(root, split='train', transform=None, partial_labels=None):
    """创建 APTOS2019 FolderDataset（5类序数 DR 分级，与 MESSIDOR2 类别定义相同）。"""
    return FolderDataset(root, APTOS2019_FOLDER_TO_LABEL, split, transform, partial_labels)


def get_mmac_dataset(root, split='train', transform=None, partial_labels=None):
    """创建 MMAC FolderDataset（5类序数近视黄斑病变分级）。"""
    return FolderDataset(root, MMAC_FOLDER_TO_LABEL, split, transform, partial_labels)


def get_drtid_dataset(root, split='train', transform=None, partial_labels=None):
    """创建 DRTiD FolderDataset（5类序数 DR 分级，真实世界标注噪声）。"""
    return FolderDataset(root, DRTID_FOLDER_TO_LABEL, split, transform, partial_labels)


def get_covidgr_dataset(root, split='train', transform=None, partial_labels=None):
    """创建 COVIDGR FolderDataset（5类序数 COVID 严重程度分级）。"""
    return FolderDataset(root, COVIDGR_FOLDER_TO_LABEL, split, transform, partial_labels)


def get_kneeoa_dataset(root, split='train', transform=None, partial_labels=None):
    """创建 Knee OA FolderDataset（5类序数 KL 分级）。"""
    return FolderDataset(root, KNEEOA_FOLDER_TO_LABEL, split, transform, partial_labels)


def get_breastidc_dataset(root, split='train', transform=None, partial_labels=None):
    """创建 BreastIDC FolderDataset（3类序数组织学分级）。"""
    return FolderDataset(root, BREASTIDC_FOLDER_TO_LABEL, split, transform, partial_labels)


class ACNE04Dataset(Dataset):
    """
    ACNE04 痤疮严重程度分级数据集（4类有序）。

    使用 txt 文件指定训练/测试划分（5-fold CV 格式）。
    txt 每行：filename  label  extra

    目录结构：
        root/
          Classification/
            JPEGImages/   (所有图像)
            NNEW_trainval_0.txt ~ NNEW_trainval_4.txt
            NNEW_test_0.txt     ~ NNEW_test_4.txt
    """

    def __init__(self, root, split='train', fold=0, val_ratio=0.15,
                 seed=42, transform=None, partial_labels=None):
        self.root = root
        self.split = split
        cls_dir = os.path.join(root, 'Classification')
        img_dir = os.path.join(cls_dir, 'JPEGImages')

        def read_txt(path):
            items = []
            with open(path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        items.append((parts[0], int(parts[1])))
            return items

        if split in ('train', 'val'):
            all_items = read_txt(os.path.join(cls_dir, f'NNEW_trainval_{fold}.txt'))
            # stratified train/val split
            rng = np.random.default_rng(seed)
            labels_arr = np.array([lb for _, lb in all_items])
            train_idx, val_idx = [], []
            for cls in np.unique(labels_arr):
                idx = np.where(labels_arr == cls)[0]
                idx = rng.permutation(idx).tolist()
                n_val = max(1, int(len(idx) * val_ratio))
                val_idx.extend(idx[:n_val])
                train_idx.extend(idx[n_val:])
            chosen = train_idx if split == 'train' else val_idx
            items = [all_items[i] for i in chosen]
        elif split == 'test':
            items = read_txt(os.path.join(cls_dir, f'NNEW_test_{fold}.txt'))
        else:  # 'all'
            items = read_txt(os.path.join(cls_dir, f'NNEW_trainval_{fold}.txt'))
            items += read_txt(os.path.join(cls_dir, f'NNEW_test_{fold}.txt'))

        self.paths = [os.path.join(img_dir, fn) for fn, _ in items]
        self.labels = np.array([lb for _, lb in items], dtype=np.int64)

        if partial_labels is not None:
            self.partial_labels = np.asarray(partial_labels)[:len(self.paths)]
        else:
            self.partial_labels = None
        self.transform = transform or get_transforms(split)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert('RGB')
        image = self.transform(image)
        label = int(self.labels[idx])
        if self.partial_labels is not None:
            return image, label, self.partial_labels[idx]
        return image, label

    def get_class_counts(self):
        unique, counts = np.unique(self.labels, return_counts=True)
        return {int(u): int(c) for u, c in zip(unique, counts)}


def get_acne04_dataset(root, split='train', fold=0, transform=None,
                       partial_labels=None):
    """创建 ACNE04 Dataset（4类有序痤疮分级）。"""
    return ACNE04Dataset(root, split, fold=fold, transform=transform,
                         partial_labels=partial_labels)


class SICAPv2Dataset(Dataset):
    """
    SICAPv2 前列腺癌 Gleason 分级数据集（4类有序）。

    标签由 xlsx 文件指定（NC/G3/G4/G5 列取 argmax）。
    使用固定 test set + Val1 fold 作为 val set。

    目录结构：
        root/
          images/          (所有 patch 图像)
          partition/
            Test/Train.xlsx, Test/Test.xlsx
            Validation/Val1/Train.xlsx, Val1/Test.xlsx
    """

    LABEL_COLS = ['NC', 'G3', 'G4', 'G5']

    def __init__(self, root, split='train', val_fold=1,
                 transform=None, partial_labels=None):
        self.root = root
        self.split = split
        img_dir = os.path.join(root, 'images')

        def load_xlsx(path):
            df = pd.read_excel(path)
            items = []
            for _, row in df.iterrows():
                label = int(np.argmax([row[c] for c in self.LABEL_COLS]))
                items.append((row['image_name'], label))
            return items

        part_dir = os.path.join(root, 'partition')
        if split == 'train':
            # Val fold 的 Train.xlsx（去掉 val 部分的训练集）
            items = load_xlsx(os.path.join(part_dir, f'Validation/Val{val_fold}/Train.xlsx'))
        elif split == 'val':
            # Val fold 的 Test.xlsx 作为验证集
            items = load_xlsx(os.path.join(part_dir, f'Validation/Val{val_fold}/Test.xlsx'))
        elif split == 'test':
            items = load_xlsx(os.path.join(part_dir, 'Test/Test.xlsx'))
        else:  # 'all'
            items = load_xlsx(os.path.join(part_dir, 'Test/Train.xlsx'))
            items += load_xlsx(os.path.join(part_dir, 'Test/Test.xlsx'))

        self.paths = [os.path.join(img_dir, fn) for fn, _ in items]
        self.labels = np.array([lb for _, lb in items], dtype=np.int64)

        if partial_labels is not None:
            self.partial_labels = np.asarray(partial_labels)[:len(self.paths)]
        else:
            self.partial_labels = None
        self.transform = transform or get_transforms(split)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert('RGB')
        image = self.transform(image)
        label = int(self.labels[idx])
        if self.partial_labels is not None:
            return image, label, self.partial_labels[idx]
        return image, label

    def get_class_counts(self):
        unique, counts = np.unique(self.labels, return_counts=True)
        return {int(u): int(c) for u, c in zip(unique, counts)}


def get_sicapv2_dataset(root, split='train', transform=None, partial_labels=None):
    """创建 SICAPv2 Dataset（4类有序 Gleason 分级）。"""
    return SICAPv2Dataset(root, split, transform=transform,
                          partial_labels=partial_labels)


class Messidor2Dataset(Dataset):
    """
    Args:
        csv_path:     路径到 messidor_data.csv
        img_dir:      图像文件夹路径
        split:        'train' | 'val' | 'test' | 'all'
        val_ratio:    验证集比例（默认 0.1，固定划分模式）
        test_ratio:   测试集比例（默认 0.2，固定划分模式）
        seed:         随机种子（固定划分模式用于 shuffle；CV 模式用于 val 二次采样）
        n_folds:      交叉验证折数（None 表示使用固定划分）
        fold:         当前折索引，0-indexed（n_folds 不为 None 时生效）
        transform:    自定义 transform（None 时使用默认）
        partial_labels: np.ndarray shape (N, C)，候选标签矩阵（可选）

    交叉验证模式（n_folds 不为 None）：
        - 每折：test = 第 fold 折（~1/n_folds），
                val  = 从剩余折里按 val_ratio 分层采样（约 10%），
                train = 其余样本（约 70%）
        - 类别分层保证每折类别比例一致
    """

    def __init__(self, csv_path, img_dir, split='train',
                 val_ratio=0.1, test_ratio=0.2, seed=42,
                 n_folds=None, fold=0,
                 transform=None, partial_labels=None):

        self.img_dir = img_dir
        self.split = split

        df = pd.read_csv(csv_path)
        df['label_3class'] = df['diagnosis'].map(LABEL_MAP_3CLASS)
        all_idx = df.index.tolist()
        pos_map = {row_idx: pos for pos, row_idx in enumerate(all_idx)}

        rng = np.random.default_rng(seed)
        train_idx, val_idx, test_idx = [], [], []

        if n_folds is not None:
            # ── 交叉验证模式 ─────────────────────────────────
            # 按类别分层，把每类样本均匀分进 n_folds 折
            for cls in sorted(df['label_3class'].unique()):
                idx = df[df['label_3class'] == cls].index.tolist()
                idx = rng.permutation(idx).tolist()
                # 将该类样本切成 n_folds 段
                folds = [idx[i::n_folds] for i in range(n_folds)]
                test_idx += folds[fold]
                # 剩余折合并为 remaining
                remaining = []
                for f in range(n_folds):
                    if f != fold:
                        remaining += folds[f]
                # 从 remaining 里按 val_ratio 采样作为 val
                rng2 = np.random.default_rng(seed + fold)
                remaining_perm = rng2.permutation(remaining).tolist()
                n_val = max(1, int(len(idx) * val_ratio))
                val_idx   += remaining_perm[:n_val]
                train_idx += remaining_perm[n_val:]
        else:
            # ── 固定划分模式（向后兼容）───────────────────────
            for cls in sorted(df['label_3class'].unique()):
                idx = df[df['label_3class'] == cls].index.tolist()
                idx = rng.permutation(idx).tolist()
                n = len(idx)
                n_test = int(n * test_ratio)
                n_val  = int(n * val_ratio)
                test_idx  += idx[:n_test]
                val_idx   += idx[n_test:n_test + n_val]
                train_idx += idx[n_test + n_val:]

        split_map = {'train': train_idx, 'val': val_idx,
                     'test': test_idx, 'all': all_idx}
        chosen     = split_map[split]
        chosen_pos = [pos_map[i] for i in chosen]

        self.df        = df.loc[chosen].reset_index(drop=True)
        self.labels    = self.df['label_3class'].values.astype(np.int64)
        self.filenames = self.df['id_code'].values

        if partial_labels is not None:
            self.partial_labels = partial_labels[chosen_pos]
        else:
            self.partial_labels = None

        self.transform = transform or get_transforms(split, img_size=224)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.filenames[idx])
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        label = self.labels[idx]

        if self.partial_labels is not None:
            return image, label, self.partial_labels[idx]
        return image, label

    def get_class_counts(self):
        counts = {name: 0 for name in CLASS_NAMES}
        for c, name in enumerate(CLASS_NAMES):
            counts[name] = int((self.labels == c).sum())
        return counts


PAPILA_CLASS_FOLDERS = ['anormal', 'bsuspectglaucoma', 'cglaucoma']
PAPILA_CLASS_NAMES   = ['Normal', 'Suspect Glaucoma', 'Glaucoma']


class PAPILADataset(Dataset):
    """
    PAPILA 青光眼分级数据集（3类序数）。

    目录结构（ImageFolder 风格）：
        root/
          train/  anormal/  bsuspectglaucoma/  cglaucoma/
          val/    ...
          test/   ...

    类别映射（序数）：
        anormal          → 0  (正常)
        bsuspectglaucoma → 1  (疑似青光眼)
        cglaucoma        → 2  (青光眼)

    支持两种模式：
        - 预定义划分（n_folds=None）：直接读 train/val/test 文件夹
        - 交叉验证（n_folds=K）：合并全部数据，按类别分层切 K 折

    Args:
        root:           PAPILA 根目录（含 train/val/test 子目录）
        split:          'train' | 'val' | 'test' | 'all'
        n_folds:        CV 折数；None 表示使用预定义划分
        fold:           当前测试折索引（0-indexed，仅 CV 模式有效）
        seed:           随机种子
        val_ratio:      CV 模式下从非测试折里抽取的 val 比例
        transform:      图像变换
        partial_labels: (N, C) 候选标签矩阵（可选）
    """

    def __init__(self, root, split='train',
                 n_folds=None, fold=0, seed=42, val_ratio=0.1,
                 transform=None, partial_labels=None):

        self.root  = root
        self.split = split

        cls_folders = PAPILA_CLASS_FOLDERS

        if n_folds is not None:
            # ── 交叉验证模式：合并所有子集，重新分层切折 ──────────
            all_paths, all_labels = [], []
            for split_name in ['train', 'val', 'test']:
                for cls_idx, cls_name in enumerate(cls_folders):
                    folder = os.path.join(root, split_name, cls_name)
                    if not os.path.isdir(folder):
                        continue
                    for fn in sorted(os.listdir(folder)):
                        if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                            all_paths.append(os.path.join(folder, fn))
                            all_labels.append(cls_idx)

            all_paths  = np.array(all_paths)
            all_labels = np.array(all_labels)

            rng = np.random.default_rng(seed)
            train_idx, val_idx, test_idx = [], [], []

            for cls_idx in range(len(cls_folders)):
                idx = np.where(all_labels == cls_idx)[0]
                idx = rng.permutation(idx).tolist()
                folds = [idx[i::n_folds] for i in range(n_folds)]
                test_idx += folds[fold]
                remaining = []
                for f in range(n_folds):
                    if f != fold:
                        remaining += folds[f]
                rng2 = np.random.default_rng(seed + fold)
                remaining_perm = rng2.permutation(remaining).tolist()
                n_val = max(1, int(len(idx) * val_ratio))
                val_idx   += remaining_perm[:n_val]
                train_idx += remaining_perm[n_val:]

            split_map = {'train': train_idx, 'val': val_idx,
                         'test': test_idx, 'all': list(range(len(all_paths)))}
            chosen = split_map[split]

            self.paths  = all_paths[chosen].tolist()
            self.labels = all_labels[chosen].tolist()

        else:
            # ── 预定义划分模式：直接读对应文件夹 ─────────────────
            if split == 'all':
                use_splits = ['train', 'val', 'test']
            else:
                use_splits = [split]

            paths, labels = [], []
            for split_name in use_splits:
                for cls_idx, cls_name in enumerate(cls_folders):
                    folder = os.path.join(root, split_name, cls_name)
                    if not os.path.isdir(folder):
                        continue
                    for fn in sorted(os.listdir(folder)):
                        if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                            paths.append(os.path.join(folder, fn))
                            labels.append(cls_idx)

            self.paths  = paths
            self.labels = labels

        self.labels = np.array(self.labels, dtype=np.int64)

        if partial_labels is not None:
            self.partial_labels = partial_labels
        else:
            self.partial_labels = None

        self.transform = transform or get_transforms(split, img_size=224)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert('RGB')
        image = self.transform(image)
        label = int(self.labels[idx])

        if self.partial_labels is not None:
            return image, label, self.partial_labels[idx]
        return image, label

    def get_class_counts(self):
        counts = {}
        for i, name in enumerate(PAPILA_CLASS_NAMES):
            counts[name] = int((self.labels == i).sum())
        return counts


if __name__ == '__main__':
    CSV = 'D:/research/datasets/messidor2/messidor_data.csv'
    IMG_DIR = 'D:/research/datasets/messidor2/messidor-2/messidor-2/preprocess'

    for split in ['train', 'val', 'test']:
        ds = Messidor2Dataset(CSV, IMG_DIR, split=split)
        print(f'{split:5s}: {len(ds):4d} samples | {ds.get_class_counts()}')

    # 测试一个 batch
    img, label = ds[0]
    print(f'\nSample image shape: {img.shape}, label: {label}')
