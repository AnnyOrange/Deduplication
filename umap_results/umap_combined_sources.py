#!/usr/bin/env python3
"""
UMAP 可视化脚本 - 比较不同数据源的 SigLIP2 特征分布

数据源:
- siglip2_features: 1-channel 正常显微镜图像 (来自 sharding.py)
- siglip2_features_3ch: 3-channel RGB 图像 (来自 sharding_3channel.py)
- siglip2_features_slfm: SLFM 2P 多帧数据 (来自 sharding_slfm.py)
- siglip2_features_highNA: HighNA 2P 多帧数据 (来自 sharding_highNA.py)

输出:
- distribution_check.png: 各数据源内部余弦相似度分布
- umap_visualization.png: UMAP 降维可视化
- feature_stats.txt: 特征统计信息
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from tqdm import tqdm
from datetime import datetime

# 设置中文字体（如果需要）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 配置
# ============================================
BASE_DIR = "/mnt/huawei_deepcad"
OUTPUT_DIR = "/mnt/huawei_deepcad/ssl-data-curation/umap_results"

# 数据源配置
DATA_SOURCES = {
    "Normal (1ch)": os.path.join(BASE_DIR, "siglip2_features"),
    "RGB (3ch)": os.path.join(BASE_DIR, "siglip2_features_3ch"),
    "SLFM (2P)": os.path.join(BASE_DIR, "siglip2_features_slfm"),
    # "HighNA (2P)": os.path.join(BASE_DIR, "siglip2_features_highNA"),  # 暂时注释，等提取完成后取消
}

# 采样参数
SAMPLE_SIZE_PER_SOURCE = 10000  # 每个数据源采样数量
SAMPLES_PER_FILE = 50           # 每个文件最多采样数量（防止单个大文件主导）
RANDOM_SEED = 42

# UMAP 参数
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_METRIC = 'cosine'

# ============================================
# 核心函数
# ============================================

def load_sample_features(folder_path: str, sample_size: int = 10000, 
                         samples_per_file: int = 50, seed: int = 42) -> np.ndarray:
    """
    从文件夹加载特征并均匀采样
    
    策略: 
    1. 先随机打乱文件列表
    2. 每个文件最多采 samples_per_file 个样本
    3. 直到达到 sample_size 总数
    
    这样可以避免:
    - 只采到开头的文件（时间偏差）
    - 单个大文件主导采样（文件大小偏差）
    """
    files = glob.glob(os.path.join(folder_path, "*.npy"))
    
    if not files:
        print(f"  [WARN] No .npy files found in {folder_path}")
        return np.array([])
    
    np.random.seed(seed)
    np.random.shuffle(files)
    
    features = []
    count = 0
    
    for f in tqdm(files, desc=f"Loading {os.path.basename(folder_path)}", leave=False):
        try:
            data = np.load(f)
            
            if len(data.shape) == 1:
                data = data.reshape(1, -1)
            
            if data.shape[0] == 0:
                continue
            
            # 每个文件最多采 samples_per_file 个
            n_to_sample = min(data.shape[0], samples_per_file)
            idx = np.random.choice(data.shape[0], size=n_to_sample, replace=False)
            features.append(data[idx])
            count += n_to_sample
            
            if count >= sample_size:
                break
                
        except Exception as e:
            print(f"  [WARN] Failed to load {f}: {e}")
            continue
    
    if not features:
        return np.array([])
    
    all_feats = np.vstack(features)[:sample_size]
    return all_feats


def compute_intra_similarity(features: np.ndarray, n_pairs: int = 5000) -> np.ndarray:
    """
    计算数据集内部的余弦相似度分布
    
    随机采样 n_pairs 对样本，计算它们的余弦相似度
    高相似度 -> 数据重复性高
    """
    if len(features) < 2:
        return np.array([])
    
    # 归一化
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    features_norm = features / (norm + 1e-10)
    
    # 随机采样配对
    n = len(features)
    idx_a = np.random.randint(0, n, n_pairs)
    idx_b = np.random.randint(0, n, n_pairs)
    
    # 避免自己和自己比较
    mask = idx_a != idx_b
    idx_a = idx_a[mask]
    idx_b = idx_b[mask]
    
    # 计算余弦相似度
    sims = (features_norm[idx_a] * features_norm[idx_b]).sum(axis=1)
    return sims


def plot_similarity_distributions(all_sims: dict, output_path: str):
    """绘制余弦相似度分布直方图"""
    plt.figure(figsize=(12, 5))
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B']
    
    for i, (label, sims) in enumerate(all_sims.items()):
        if len(sims) == 0:
            continue
        plt.hist(sims, bins=50, alpha=0.5, label=f'{label} (μ={sims.mean():.3f})', 
                 density=True, color=colors[i % len(colors)])
    
    plt.xlabel('Cosine Similarity', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title('Intra-dataset Cosine Similarity Distribution\n(Higher = More Redundancy)', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_umap_visualization(embeddings: dict, labels: dict, output_path: str):
    """绘制 UMAP 降维可视化"""
    plt.figure(figsize=(14, 10))
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B']
    
    for i, (label, emb) in enumerate(embeddings.items()):
        if len(emb) == 0:
            continue
        plt.scatter(emb[:, 0], emb[:, 1], s=1, label=label, 
                   alpha=0.6, color=colors[i % len(colors)])
    
    plt.xlabel('UMAP-1', fontsize=12)
    plt.ylabel('UMAP-2', fontsize=12)
    plt.title('Feature Space Distribution (SigLIP2 Embeddings)\nvia UMAP', fontsize=14)
    plt.legend(fontsize=10, markerscale=5)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def write_stats_report(stats: dict, output_path: str):
    """输出统计报告"""
    with open(output_path, 'w') as f:
        f.write(f"Feature Statistics Report\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        
        for label, stat in stats.items():
            f.write(f"【{label}】\n")
            f.write(f"  Source: {stat['source']}\n")
            f.write(f"  NPY files: {stat['n_files']}\n")
            f.write(f"  Sampled features: {stat['n_samples']}\n")
            f.write(f"  Feature dim: {stat['dim']}\n")
            f.write(f"  Mean cosine sim: {stat['mean_sim']:.4f}\n")
            f.write(f"  Std cosine sim: {stat['std_sim']:.4f}\n")
            f.write(f"  Feature norm (mean): {stat['mean_norm']:.4f}\n")
            f.write("\n")
    
    print(f"  Saved: {output_path}")


# ============================================
# 主函数
# ============================================

def main():
    print("=" * 60)
    print("UMAP Visualization for SigLIP2 Features")
    print("=" * 60)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 加载数据
    print("\n[1/4] Loading features...")
    all_features = {}
    stats = {}
    
    for label, folder in DATA_SOURCES.items():
        print(f"\n  Processing: {label}")
        
        # 统计文件数
        npy_files = glob.glob(os.path.join(folder, "*.npy"))
        n_files = len(npy_files)
        print(f"    Found {n_files} .npy files")
        
        if n_files == 0:
            print(f"    [SKIP] No data available")
            continue
        
        # 加载采样
        feats = load_sample_features(
            folder, 
            sample_size=SAMPLE_SIZE_PER_SOURCE,
            samples_per_file=SAMPLES_PER_FILE,
            seed=RANDOM_SEED
        )
        
        if len(feats) == 0:
            print(f"    [SKIP] Failed to load any features")
            continue
        
        all_features[label] = feats
        print(f"    Loaded: {feats.shape}")
        
        # 基础统计
        stats[label] = {
            'source': folder,
            'n_files': n_files,
            'n_samples': len(feats),
            'dim': feats.shape[1] if len(feats.shape) > 1 else 0,
            'mean_norm': np.linalg.norm(feats, axis=1).mean(),
            'mean_sim': 0,
            'std_sim': 0
        }
    
    if len(all_features) == 0:
        print("\n[ERROR] No data loaded. Exiting.")
        return
    
    # 2. 计算内部相似度
    print("\n[2/4] Computing intra-dataset similarities...")
    all_sims = {}
    
    for label, feats in all_features.items():
        sims = compute_intra_similarity(feats)
        all_sims[label] = sims
        stats[label]['mean_sim'] = sims.mean() if len(sims) > 0 else 0
        stats[label]['std_sim'] = sims.std() if len(sims) > 0 else 0
        print(f"  {label}: mean_sim={sims.mean():.4f}, std={sims.std():.4f}")
    
    # 3. 绘制相似度分布
    print("\n[3/4] Plotting similarity distributions...")
    plot_similarity_distributions(all_sims, os.path.join(OUTPUT_DIR, "distribution_check.png"))
    
    # 4. UMAP 降维
    print("\n[4/4] Running UMAP (this may take a while)...")
    try:
        import umap
    except ImportError:
        print("  [ERROR] umap-learn not installed. Run: pip install umap-learn")
        print("  Skipping UMAP visualization.")
        write_stats_report(stats, os.path.join(OUTPUT_DIR, "feature_stats.txt"))
        return
    
    # 合并所有特征
    combined_feats = []
    combined_labels = []
    label_to_idx = {}
    
    for i, (label, feats) in enumerate(all_features.items()):
        combined_feats.append(feats)
        combined_labels.extend([i] * len(feats))
        label_to_idx[label] = i
    
    combined_feats = np.vstack(combined_feats)
    combined_labels = np.array(combined_labels)
    
    print(f"  Total samples: {len(combined_feats)}")
    print(f"  Running UMAP with n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST}...")
    
    reducer = umap.UMAP(
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_SEED,
        verbose=True
    )
    
    embedding = reducer.fit_transform(combined_feats)
    
    # 分离各数据源的 embedding
    embeddings_by_label = {}
    for label, idx in label_to_idx.items():
        mask = combined_labels == idx
        embeddings_by_label[label] = embedding[mask]
    
    # 绘制 UMAP
    plot_umap_visualization(embeddings_by_label, label_to_idx, 
                           os.path.join(OUTPUT_DIR, "umap_visualization.png"))
    
    # 输出统计报告
    write_stats_report(stats, os.path.join(OUTPUT_DIR, "feature_stats.txt"))
    
    print("\n" + "=" * 60)
    print("Done! Results saved to:", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()

