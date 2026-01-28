#!/usr/bin/env python3
"""
单数据集 UMAP 可视化脚本 - 对单个数据源进行详细分析

用法:
    python umap_single_dataset.py --source siglip2_features_slfm
    python umap_single_dataset.py --source siglip2_features --sample_size 20000
    python umap_single_dataset.py --source siglip2_features_3ch --output_dir ./results_3ch

输出:
- {source}_umap.png: UMAP 降维可视化
- {source}_distribution.png: 余弦相似度分布
- {source}_stats.txt: 特征统计信息
- {source}_sample_paths.txt: 采样样本的路径（用于追溯）
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import argparse
from tqdm import tqdm
from datetime import datetime
try:
    from sklearn.neighbors import NearestNeighbors
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("[WARN] sklearn not available, will use slower method")

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 配置
# ============================================
BASE_DIR = "/mnt/huawei_deepcad"

# 预定义的数据源
AVAILABLE_SOURCES = {
    "siglip2_features": "Normal (1ch)",
    "siglip2_features_3ch": "RGB (3ch)",
    "siglip2_features_slfm": "SLFM (2P)",
    "siglip2_features_highNA": "HighNA (2P)",
}

# UMAP 参数
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_METRIC = 'cosine'

# ============================================
# 核心函数
# ============================================

def load_features_with_paths(folder_path: str, sample_size: int = 10000, 
                            samples_per_file: int = 50, seed: int = 42, use_all: bool = False):
    """
    从文件夹加载特征，同时记录对应的路径
    
    Args:
        use_all: 如果为 True，加载所有数据，忽略 sample_size 和 samples_per_file
    
    Returns:
        features: np.ndarray, shape=(n_samples, feature_dim)
        paths: list[str], 对应的路径列表
    """
    files = glob.glob(os.path.join(folder_path, "*.npy"))
    txt_files = glob.glob(os.path.join(folder_path, "valid_paths_*.txt"))
    
    if not files:
        print(f"  [WARN] No .npy files found in {folder_path}")
        return np.array([]), []
    
    # 构建路径映射：npy -> txt
    npy_to_txt = {}
    for txt_file in txt_files:
        # 提取 shard_id: valid_paths_task_000000_std_h683_w945.txt -> task_000000_std_h683_w945
        basename = os.path.basename(txt_file)
        if basename.startswith("valid_paths_"):
            shard_id = basename.replace("valid_paths_", "").replace(".txt", "")
            npy_name = f"features_{shard_id}.npy"
            npy_path = os.path.join(folder_path, npy_name)
            if os.path.exists(npy_path):
                npy_to_txt[npy_path] = txt_file
    
    if not use_all:
        np.random.seed(seed)
        np.random.shuffle(files)
    
    features = []
    paths = []
    count = 0
    
    for npy_file in tqdm(files, desc=f"Loading {os.path.basename(folder_path)}"):
        try:
            data = np.load(npy_file)
            
            if len(data.shape) == 1:
                data = data.reshape(1, -1)
            
            if data.shape[0] == 0:
                continue
            
            # 读取对应的路径文件
            txt_file = npy_to_txt.get(npy_file)
            file_paths = []
            if txt_file:
                try:
                    with open(txt_file, 'r') as f:
                        file_paths = [line.strip() for line in f if line.strip()]
                except:
                    pass
            
            if use_all:
                # 使用全部数据
                features.append(data)
                
                # 记录路径
                if len(file_paths) == data.shape[0]:
                    paths.extend(file_paths)
                else:
                    # 路径数量不匹配，使用文件名 + 索引
                    paths.extend([f"{npy_file}::idx_{i}" for i in range(data.shape[0])])
                
                count += data.shape[0]
            else:
                # 采样模式
                n_to_sample = min(data.shape[0], samples_per_file)
                idx = np.random.choice(data.shape[0], size=n_to_sample, replace=False)
                
                features.append(data[idx])
                
                # 记录路径
                if len(file_paths) == data.shape[0]:
                    sampled_paths = [file_paths[i] for i in idx]
                else:
                    sampled_paths = [f"{npy_file}::idx_{i}" for i in idx]
                
                paths.extend(sampled_paths)
                count += n_to_sample
                
                if count >= sample_size:
                    # 截断到 sample_size
                    excess = count - sample_size
                    if excess > 0:
                        features[-1] = features[-1][:-excess]
                        paths = paths[:-excess]
                    break
                
        except Exception as e:
            print(f"  [WARN] Failed to load {npy_file}: {e}")
            continue
    
    if not features:
        return np.array([]), []
    
    all_feats = np.vstack(features)
    return all_feats, paths


def compute_intra_similarity(features: np.ndarray, n_pairs: int = 5000) -> np.ndarray:
    """
    计算数据集内部的余弦相似度分布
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


def plot_similarity_distribution(sims: np.ndarray, output_path: str, source_label: str):
    """绘制余弦相似度分布直方图"""
    if len(sims) == 0:
        print(f"  [WARN] No similarity data to plot")
        return
    
    plt.figure(figsize=(12, 6))
    
    plt.hist(sims, bins=50, alpha=0.7, color='#2E86AB', edgecolor='black', linewidth=0.5)
    
    # 添加统计信息
    mean_sim = sims.mean()
    std_sim = sims.std()
    median_sim = np.median(sims)
    
    plt.axvline(mean_sim, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_sim:.3f}')
    plt.axvline(median_sim, color='green', linestyle='--', linewidth=2, label=f'Median: {median_sim:.3f}')
    
    plt.xlabel('Cosine Similarity', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title(f'Intra-dataset Cosine Similarity Distribution\n{source_label}\n(μ={mean_sim:.3f}, σ={std_sim:.3f})', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def compute_density(embedding: np.ndarray, k: int = 50):
    """
    计算每个点的局部密度（基于 k 最近邻的平均距离）
    
    Args:
        embedding: UMAP 嵌入，shape=(n_samples, 2)
        k: 用于计算密度的最近邻数量
    
    Returns:
        density: 密度值数组，值越大表示密度越高
    """
    n_samples = len(embedding)
    k = min(k, n_samples - 1)  # 确保 k 不超过样本数
    
    print(f"  Computing density using {k} nearest neighbors...")
    
    if HAS_SKLEARN:
        # 使用 sklearn 的 KDTree/BallTree，效率高得多
        # 对于大数据集，使用 'ball_tree' 或 'kd_tree' 算法
        nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto', 
                               metric='euclidean', n_jobs=-1)
        nbrs.fit(embedding)
        
        # 查询每个点的 k+1 个最近邻（包括自己）
        distances, _ = nbrs.kneighbors(embedding)
        
        # 排除自己（第一个距离为0），取前 k 个最近邻
        distances = distances[:, 1:k+1]
    else:
        # 回退到简单方法（仅用于小数据集）
        if n_samples > 10000:
            print("  [WARN] Large dataset without sklearn, using approximate method")
            # 使用随机采样估算
            sample_size = min(10000, n_samples)
            sample_idx = np.random.choice(n_samples, sample_size, replace=False)
            sample_embedding = embedding[sample_idx]
            
            from scipy.spatial.distance import cdist
            distances_all = cdist(embedding, sample_embedding, metric='euclidean')
            distances = np.sort(distances_all, axis=1)[:, :k]
        else:
            from scipy.spatial.distance import cdist
            distances_all = cdist(embedding, embedding, metric='euclidean')
            distances = np.sort(distances_all, axis=1)[:, 1:k+1]
    
    # 密度 = 1 / (平均最近邻距离 + epsilon)
    # 距离越小，密度越高
    mean_distances = distances.mean(axis=1)
    epsilon = 1e-6
    density = 1.0 / (mean_distances + epsilon)
    
    return density


def plot_umap_visualization(embedding: np.ndarray, output_path: str, source_label: str):
    """绘制 UMAP 降维可视化"""
    if len(embedding) == 0:
        print(f"  [WARN] No embedding data to plot")
        return
    
    n_samples = len(embedding)
    plt.figure(figsize=(12, 10))
    
    # 计算密度
    density = compute_density(embedding)
    
    # 使用颜色映射显示密度
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1], s=1, alpha=0.6, 
                         c=density, cmap='viridis')
    plt.colorbar(scatter, label='Local Density')
    
    plt.xlabel('UMAP-1', fontsize=12)
    plt.ylabel('UMAP-2', fontsize=12)
    plt.title(f'Feature Space Distribution (UMAP)\n{source_label}\n{n_samples} samples', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def write_stats_report(stats: dict, output_path: str, source_label: str):
    """输出统计报告"""
    with open(output_path, 'w') as f:
        f.write(f"Feature Statistics Report\n")
        f.write(f"Dataset: {source_label}\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Source Directory: {stats['source']}\n")
        f.write(f"NPY Files: {stats['n_files']}\n")
        f.write(f"Sampled Features: {stats['n_samples']}\n")
        f.write(f"Feature Dimension: {stats['dim']}\n")
        f.write(f"\n")
        
        f.write("Similarity Statistics:\n")
        f.write(f"  Mean Cosine Similarity: {stats['mean_sim']:.4f}\n")
        f.write(f"  Std Cosine Similarity: {stats['std_sim']:.4f}\n")
        f.write(f"  Median Cosine Similarity: {stats['median_sim']:.4f}\n")
        f.write(f"  Min Cosine Similarity: {stats['min_sim']:.4f}\n")
        f.write(f"  Max Cosine Similarity: {stats['max_sim']:.4f}\n")
        f.write(f"\n")
        
        f.write("Feature Norm Statistics:\n")
        f.write(f"  Mean Norm: {stats['mean_norm']:.4f}\n")
        f.write(f"  Std Norm: {stats['std_norm']:.4f}\n")
        f.write(f"  Min Norm: {stats['min_norm']:.4f}\n")
        f.write(f"  Max Norm: {stats['max_norm']:.4f}\n")
    
    print(f"  Saved: {output_path}")


def write_sample_paths(paths: list, output_path: str):
    """保存采样样本的路径"""
    with open(output_path, 'w') as f:
        f.write(f"Sampled Feature Paths\n")
        f.write(f"Total: {len(paths)} samples\n")
        f.write("=" * 60 + "\n\n")
        for i, path in enumerate(paths):
            f.write(f"{i}\t{path}\n")
    
    print(f"  Saved: {output_path}")


# ============================================
# 主函数
# ============================================

def main():
    parser = argparse.ArgumentParser(description='Single Dataset UMAP Visualization')
    parser.add_argument('--source', type=str, required=True,
                       help=f'Data source name. Available: {", ".join(AVAILABLE_SOURCES.keys())}')
    parser.add_argument('--source_path', type=str, default=None,
                       help='Custom source path (overrides --source)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory (default: ./umap_results/{source})')
    parser.add_argument('--sample_size', type=int, default=10000,
                       help='Number of samples to use (default: 10000). Ignored if --use_all is set.')
    parser.add_argument('--samples_per_file', type=int, default=50,
                       help='Max samples per file (default: 50). Ignored if --use_all is set.')
    parser.add_argument('--use_all', action='store_true',
                       help='Use all data instead of sampling (ignores --sample_size and --samples_per_file)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42). Ignored if --use_all is set.')
    parser.add_argument('--n_neighbors', type=int, default=15,
                       help='UMAP n_neighbors parameter (default: 15)')
    parser.add_argument('--min_dist', type=float, default=0.1,
                       help='UMAP min_dist parameter (default: 0.1)')
    parser.add_argument('--no_paths', action='store_true',
                       help='Skip saving sample paths file')
    
    args = parser.parse_args()
    
    # 确定数据源路径和标签
    if args.source_path:
        source_path = args.source_path
        source_label = os.path.basename(source_path)
    else:
        if args.source not in AVAILABLE_SOURCES:
            print(f"[ERROR] Unknown source: {args.source}")
            print(f"Available sources: {', '.join(AVAILABLE_SOURCES.keys())}")
            return
        source_path = os.path.join(BASE_DIR, args.source)
        source_label = AVAILABLE_SOURCES[args.source]
    
    if not os.path.exists(source_path):
        print(f"[ERROR] Source directory does not exist: {source_path}")
        return
    
    # 确定输出目录
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(os.path.dirname(__file__), "umap_results", args.source)
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Single Dataset UMAP Visualization")
    print("=" * 60)
    print(f"Source: {source_label}")
    print(f"Path: {source_path}")
    print(f"Output: {output_dir}")
    if args.use_all:
        print(f"Mode: Using ALL data (no sampling)")
    else:
        print(f"Sample Size: {args.sample_size}")
    print("-" * 60)
    
    # 1. 加载数据
    print("\n[1/4] Loading features...")
    npy_files = glob.glob(os.path.join(source_path, "*.npy"))
    n_files = len(npy_files)
    print(f"  Found {n_files} .npy files")
    
    if n_files == 0:
        print("[ERROR] No .npy files found. Exiting.")
        return
    
    features, paths = load_features_with_paths(
        source_path,
        sample_size=args.sample_size,
        samples_per_file=args.samples_per_file,
        seed=args.seed,
        use_all=args.use_all
    )
    
    if len(features) == 0:
        print("[ERROR] Failed to load any features. Exiting.")
        return
    
    print(f"  Loaded: {features.shape}")
    
    # 2. 计算内部相似度
    print("\n[2/4] Computing intra-dataset similarities...")
    sims = compute_intra_similarity(features)
    print(f"  Mean similarity: {sims.mean():.4f}, Std: {sims.std():.4f}")
    
    # 3. 绘制相似度分布
    print("\n[3/4] Plotting similarity distribution...")
    dist_output = os.path.join(output_dir, f"{args.source}_distribution.png")
    plot_similarity_distribution(sims, dist_output, source_label)
    
    # 4. UMAP 降维
    print("\n[4/4] Running UMAP...")
    try:
        import umap
    except ImportError:
        print("  [ERROR] umap-learn not installed. Run: pip install umap-learn")
        print("  Skipping UMAP visualization.")
        # 仍然保存统计信息
        stats = {
            'source': source_path,
            'n_files': n_files,
            'n_samples': len(features),
            'dim': features.shape[1] if len(features.shape) > 1 else 0,
            'mean_norm': np.linalg.norm(features, axis=1).mean(),
            'std_norm': np.linalg.norm(features, axis=1).std(),
            'min_norm': np.linalg.norm(features, axis=1).min(),
            'max_norm': np.linalg.norm(features, axis=1).max(),
            'mean_sim': sims.mean() if len(sims) > 0 else 0,
            'std_sim': sims.std() if len(sims) > 0 else 0,
            'median_sim': np.median(sims) if len(sims) > 0 else 0,
            'min_sim': sims.min() if len(sims) > 0 else 0,
            'max_sim': sims.max() if len(sims) > 0 else 0,
        }
        stats_output = os.path.join(output_dir, f"{args.source}_stats.txt")
        write_stats_report(stats, stats_output, source_label)
        return
    
    print(f"  Running UMAP with n_neighbors={args.n_neighbors}, min_dist={args.min_dist}...")
    
    reducer = umap.UMAP(
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        metric=UMAP_METRIC,
        random_state=args.seed,
        verbose=True
    )
    
    embedding = reducer.fit_transform(features)
    
    # 绘制 UMAP
    umap_output = os.path.join(output_dir, f"{args.source}_umap.png")
    plot_umap_visualization(embedding, umap_output, source_label)
    
    # 5. 保存统计信息和路径
    stats = {
        'source': source_path,
        'n_files': n_files,
        'n_samples': len(features),
        'dim': features.shape[1] if len(features.shape) > 1 else 0,
        'mean_norm': np.linalg.norm(features, axis=1).mean(),
        'std_norm': np.linalg.norm(features, axis=1).std(),
        'min_norm': np.linalg.norm(features, axis=1).min(),
        'max_norm': np.linalg.norm(features, axis=1).max(),
        'mean_sim': sims.mean() if len(sims) > 0 else 0,
        'std_sim': sims.std() if len(sims) > 0 else 0,
        'median_sim': np.median(sims) if len(sims) > 0 else 0,
        'min_sim': sims.min() if len(sims) > 0 else 0,
        'max_sim': sims.max() if len(sims) > 0 else 0,
    }
    
    stats_output = os.path.join(output_dir, f"{args.source}_stats.txt")
    write_stats_report(stats, stats_output, source_label)
    
    if not args.no_paths and len(paths) > 0:
        paths_output = os.path.join(output_dir, f"{args.source}_sample_paths.txt")
        write_sample_paths(paths, paths_output)
    
    print("\n" + "=" * 60)
    print("Done! Results saved to:", output_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()

