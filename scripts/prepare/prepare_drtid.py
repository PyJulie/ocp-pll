"""
准备 DRTiD 数据集：真实世界 DR 分级噪声标注。

1. 读取 xlsx 标注文件
2. 将 1000 train 按 Grade 分层切为 ~800 train + ~200 val
3. 复制 Macula 图像 (_1.jpg) 到 ImageFolder 结构
4. 从 noisy labels (Rank) 生成 partial labels（±1 ordinal window）
5. 保存 partial_labels.npy

用法:
    python prepare_drtid.py --src <DRTiD_init_final目录> --dst datasets/DRTiD
"""
import os
import shutil
import argparse
import numpy as np
import pandas as pd

# 与 APTOS 相同的 5 类 DR 分级文件夹名
GRADE_TO_FOLDER = {
    0: 'anodr',
    1: 'bmilddr',
    2: 'cmoderatedr',
    3: 'dseveredr',
    4: 'eproliferativedr',
}
NUM_CLASSES = 5


def stratified_split(df, val_ratio=0.2, seed=42):
    """按 Grade 分层切 train/val。"""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for g in sorted(df['Grade'].unique()):
        idx = df[df['Grade'] == g].index.tolist()
        idx = rng.permutation(idx).tolist()
        n_val = max(1, int(len(idx) * val_ratio))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    return train_idx, val_idx


def generate_partial_labels(noisy_ranks, num_classes=5, window=1):
    """
    从 noisy label 生成 partial label 候选集。
    每个样本: candidate = {rank-w, ..., rank, ..., rank+w} ∩ [0, C-1]
    """
    n = len(noisy_ranks)
    pl = np.zeros((n, num_classes), dtype=np.int64)
    for i, rank in enumerate(noisy_ranks):
        lo = max(0, rank - window)
        hi = min(num_classes - 1, rank + window)
        for j in range(lo, hi + 1):
            pl[i, j] = 1
    return pl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='DRTiD_init_final 目录')
    parser.add_argument('--dst', default='datasets/DRTiD', help='输出 ImageFolder 目录')
    parser.add_argument('--output_dir', default='outputs/drtid/retfound/features',
                        help='partial labels 输出目录')
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--window', type=int, default=1, help='ordinal candidate window (±w)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # ── 读取标注 ──
    df_train_gt = pd.read_excel(os.path.join(args.src, 'final_train_gt.xlsx'))
    df_test_gt = pd.read_excel(os.path.join(args.src, 'final_test_gt.xlsx'))
    df_noise = pd.read_excel(os.path.join(args.src, 'init_all_noise.xlsx'))

    img_dir = os.path.join(args.src, 'image', 'newall_')

    # ── 分层切 train/val ──
    train_idx, val_idx = stratified_split(df_train_gt, args.val_ratio, args.seed)
    df_train = df_train_gt.loc[train_idx].reset_index(drop=True)
    df_val = df_train_gt.loc[val_idx].reset_index(drop=True)
    df_test = df_test_gt.copy()

    print(f'Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}')
    for g in range(NUM_CLASSES):
        nt = (df_train['Grade'] == g).sum()
        nv = (df_val['Grade'] == g).sum()
        ne = (df_test['Grade'] == g).sum()
        print(f'  Grade {g}: train={nt}, val={nv}, test={ne}')

    # ── 创建 ImageFolder 目录 ──
    for split in ['train', 'val', 'test']:
        for folder in GRADE_TO_FOLDER.values():
            os.makedirs(os.path.join(args.dst, split, folder), exist_ok=True)

    def copy_images(df, split_name):
        """复制 Macula 图像到对应 class 文件夹。"""
        copied = 0
        for _, row in df.iterrows():
            grade = int(row['Grade'])
            macula = str(row['Macula'])  # e.g. "0002_1"
            src_file = os.path.join(img_dir, macula + '.jpg')
            if not os.path.exists(src_file):
                print(f'  WARNING: {src_file} not found, skip')
                continue
            dst_file = os.path.join(args.dst, split_name,
                                    GRADE_TO_FOLDER[grade], macula + '.jpg')
            shutil.copy2(src_file, dst_file)
            copied += 1
        print(f'  {split_name}: copied {copied} images')

    copy_images(df_train, 'train')
    copy_images(df_val, 'val')
    copy_images(df_test, 'test')

    # ── 生成 partial labels ──
    # 需要按 FolderDataset 迭代顺序对齐：按 folder_name 排序，每个 folder 内文件名排序
    # 只对 train split 生成
    noise_map = dict(zip(df_noise['ID'], df_noise['Rank']))

    # 模拟 FolderDataset 的遍历顺序
    train_order_ranks = []
    train_order_grades = []
    for grade in sorted(GRADE_TO_FOLDER.keys()):
        folder = os.path.join(args.dst, 'train', GRADE_TO_FOLDER[grade])
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            # 从文件名提取 ID: "0002_1.jpg" -> ID=2
            img_id = int(fn.split('_')[0])
            noisy_rank = noise_map.get(img_id, grade)  # fallback to true grade
            train_order_ranks.append(noisy_rank)
            train_order_grades.append(grade)

    noisy_ranks = np.array(train_order_ranks)
    true_grades = np.array(train_order_grades)
    pl = generate_partial_labels(noisy_ranks, NUM_CLASSES, args.window)

    # 统计
    correct = (noisy_ranks == true_grades).sum()
    true_in_candidate = sum(pl[i, true_grades[i]] == 1 for i in range(len(true_grades)))
    avg_cand = pl.sum(axis=1).mean()

    print(f'\nPartial labels stats (window=±{args.window}):')
    print(f'  Noisy == True: {correct}/{len(noisy_ranks)} ({correct/len(noisy_ranks)*100:.1f}%)')
    print(f'  True label in candidate set: {true_in_candidate}/{len(true_grades)} ({true_in_candidate/len(true_grades)*100:.1f}%)')
    print(f'  Avg candidate set size: {avg_cand:.2f}')
    print(f'  Candidate size distribution: {dict(zip(*np.unique(pl.sum(axis=1), return_counts=True)))}')

    # 保存
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, 'partial_labels_model_tau0.3.npy')
    np.save(out_path, pl)
    print(f'\nSaved partial labels ({pl.shape}) to {out_path}')

    # 也保存 labels.npy 供参考
    np.save(os.path.join(args.output_dir, 'labels.npy'), true_grades)
    print(f'Saved true labels ({true_grades.shape}) to {args.output_dir}/labels.npy')


if __name__ == '__main__':
    main()
