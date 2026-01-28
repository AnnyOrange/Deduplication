import numpy as np
import os
import argparse
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

# --- 配置参数 ---
RANDOM_SEED = 42

def evaluate_features(
    features_file,
    curated_indices_file=None,
    use_random=False,
    n_samples=10000,
    random_seed=RANDOM_SEED,
    n_neighbors=10
):
    """
    评估特征质量：计算轮廓系数、最近邻距离等指标
    
    Args:
        features_file: 特征文件路径
        curated_indices_file: 精选索引文件路径（当 use_random=False 时使用）
        use_random: 是否使用随机抽样
        n_samples: 随机抽样时的样本数量
        random_seed: 随机种子
        n_neighbors: 用于计算最近邻的邻居数量
    """
    # 1. 加载所有特征
    print(f"Loading all features from: {features_file}")
    try:
        all_features = np.load(features_file, mmap_mode='r')
    except FileNotFoundError:
        print(f"Error: Feature file not found at {features_file}")
        return None
    except Exception as e:
        print(f"Error loading features: {e}")
        return None
    
    print(f"Total features shape: {all_features.shape}")
    total_features = all_features.shape[0]
    
    # 2. 获取样本索引
    if use_random:
        if total_features < n_samples:
            n_samples = total_features
            print(f"Warning: Total features ({total_features}) less than requested sample size. Using all features.")
        
        print(f"Randomly sampling {n_samples} features from {total_features} total features...")
        np.random.seed(random_seed)
        sample_indices = np.random.choice(total_features, size=n_samples, replace=False)
        sample_type = "Random"
    else:
        if curated_indices_file is None:
            print("Error: curated_indices_file must be provided when use_random=False")
            return None
        
        print(f"Loading curated indices from: {curated_indices_file}")
        try:
            sample_indices = np.load(curated_indices_file)
        except FileNotFoundError:
            print(f"Error: Curated indices file not found at {curated_indices_file}")
            return None
        except Exception as e:
            print(f"Error loading curated indices: {e}")
            return None
        
        print(f"Loaded {sample_indices.size} curated indices")
        sample_type = "Curated"
    
    # 3. 提取特征
    print(f"Extracting {sample_indices.size} {sample_type.lower()} features...")
    try:
        sample_features = all_features[sample_indices]
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None
    
    print(f"Sample features shape: {sample_features.shape}")
    
    # 4. 计算最近邻距离统计
    print(f"Computing nearest neighbor distances (k={n_neighbors})...")
    try:
        nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1, metric='euclidean', n_jobs=-1)
        nbrs.fit(sample_features)
        distances, indices = nbrs.kneighbors(sample_features)
        
        # 排除自身（第一个最近邻是自己）
        neighbor_distances = distances[:, 1:]  # 排除第0列（自身）
        mean_distances = np.mean(neighbor_distances, axis=1)
        min_distances = distances[:, 1]  # 最近邻距离（排除自身）
        
        print(f"  Mean nearest neighbor distance: {np.mean(min_distances):.4f}")
        print(f"  Median nearest neighbor distance: {np.median(min_distances):.4f}")
        print(f"  Std nearest neighbor distance: {np.std(min_distances):.4f}")
        print(f"  Mean {n_neighbors}-neighbor distance: {np.mean(mean_distances):.4f}")
    except Exception as e:
        print(f"Error computing nearest neighbors: {e}")
        neighbor_distances = None
        mean_distances = None
        min_distances = None
    
    # 5. 计算轮廓系数（需要聚类，使用简化的 k-means）
    print("Computing silhouette score (this may take a while)...")
    try:
        # 使用较小的聚类数来加速计算
        n_clusters_for_silhouette = min(50, sample_features.shape[0] // 200)
        if n_clusters_for_silhouette < 2:
            print("  Warning: Not enough samples for silhouette score calculation")
            silhouette_avg = None
        else:
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=n_clusters_for_silhouette, random_state=random_seed, n_init=10, max_iter=100)
            cluster_labels = kmeans.fit_predict(sample_features)
            silhouette_avg = silhouette_score(sample_features, cluster_labels)
            print(f"  Silhouette score (k={n_clusters_for_silhouette}): {silhouette_avg:.4f}")
    except Exception as e:
        print(f"  Error computing silhouette score: {e}")
        silhouette_avg = None
    
    # 6. 计算特征多样性指标（特征向量的方差）
    print("Computing feature diversity metrics...")
    feature_variance = np.var(sample_features, axis=0)
    mean_feature_variance = np.mean(feature_variance)
    print(f"  Mean feature variance: {mean_feature_variance:.4f}")
    
    # 计算样本间的平均距离（多样性指标）
    # 使用采样来加速计算
    if sample_features.shape[0] > 1000:
        sample_size_for_diversity = 1000
        np.random.seed(random_seed)
        diversity_indices = np.random.choice(sample_features.shape[0], size=sample_size_for_diversity, replace=False)
        diversity_features = sample_features[diversity_indices]
    else:
        diversity_features = sample_features
    
    from scipy.spatial.distance import pdist
    pairwise_distances = pdist(diversity_features, metric='euclidean')
    mean_pairwise_distance = np.mean(pairwise_distances)
    print(f"  Mean pairwise distance (sampled): {mean_pairwise_distance:.4f}")
    
    # 7. 汇总结果
    results = {
        'sample_type': sample_type,
        'n_samples': sample_indices.size,
        'mean_nearest_neighbor_distance': np.mean(min_distances) if min_distances is not None else None,
        'median_nearest_neighbor_distance': np.median(min_distances) if min_distances is not None else None,
        'std_nearest_neighbor_distance': np.std(min_distances) if min_distances is not None else None,
        'mean_k_neighbor_distance': np.mean(mean_distances) if mean_distances is not None else None,
        'silhouette_score': silhouette_avg,
        'mean_feature_variance': mean_feature_variance,
        'mean_pairwise_distance': mean_pairwise_distance
    }
    
    return results


def compare_evaluations(random_results, curated_results):
    """
    对比随机抽样和精选数据的评估结果
    """
    print("\n" + "="*60)
    print("COMPARISON: Random Sampling vs. Curated Data")
    print("="*60)
    
    metrics = [
        ('Mean Nearest Neighbor Distance', 'mean_nearest_neighbor_distance', 'lower is better (more similar)'),
        ('Median Nearest Neighbor Distance', 'median_nearest_neighbor_distance', 'lower is better'),
        ('Std Nearest Neighbor Distance', 'std_nearest_neighbor_distance', 'lower is better (more consistent)'),
        ('Mean K-Neighbor Distance', 'mean_k_neighbor_distance', 'lower is better'),
        ('Silhouette Score', 'silhouette_score', 'higher is better (better clustering)'),
        ('Mean Feature Variance', 'mean_feature_variance', 'higher is better (more diverse)'),
        ('Mean Pairwise Distance', 'mean_pairwise_distance', 'higher is better (more diverse)')
    ]
    
    for metric_name, metric_key, interpretation in metrics:
        random_val = random_results.get(metric_key)
        curated_val = curated_results.get(metric_key)
        
        if random_val is None or curated_val is None:
            continue
        
        print(f"\n{metric_name}:")
        print(f"  Random:  {random_val:.4f}")
        print(f"  Curated: {curated_val:.4f}")
        print(f"  Difference: {curated_val - random_val:.4f} ({'↑' if curated_val > random_val else '↓'})")
        print(f"  ({interpretation})")
        
        # 判断哪个更好
        if 'lower is better' in interpretation:
            better = "Random" if random_val < curated_val else "Curated"
        else:
            better = "Curated" if curated_val > random_val else "Random"
        print(f"  → {better} is better for this metric")


def main():
    parser = argparse.ArgumentParser(description="Evaluate feature quality metrics")
    parser.add_argument(
        "--features_file",
        type=str,
        default="/mnt/huawei_deepcad/largedata_npy/ALLMISC_TILE/all_cell_features.npy",
        help="Path to the feature file"
    )
    parser.add_argument(
        "--curated_indices_file",
        type=str,
        default="data/cell_curation_demo/curated_datasets/2r_mul1_10000_balanced_selection.npy",
        help="Path to the curated indices file"
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=10000,
        help="Number of samples for random sampling"
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--n_neighbors",
        type=int,
        default=10,
        help="Number of neighbors for nearest neighbor analysis"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare random sampling vs curated data"
    )
    
    args = parser.parse_args()
    
    if args.compare:
        # 评估随机抽样
        print("="*60)
        print("EVALUATING: Random Sampling")
        print("="*60)
        random_results = evaluate_features(
            features_file=args.features_file,
            use_random=True,
            n_samples=args.n_samples,
            random_seed=args.random_seed,
            n_neighbors=args.n_neighbors
        )
        
        # 评估精选数据
        print("\n" + "="*60)
        print("EVALUATING: Curated Data")
        print("="*60)
        curated_results = evaluate_features(
            features_file=args.features_file,
            curated_indices_file=args.curated_indices_file,
            use_random=False,
            random_seed=args.random_seed,
            n_neighbors=args.n_neighbors
        )
        
        # 对比结果
        if random_results and curated_results:
            compare_evaluations(random_results, curated_results)
    else:
        # 只评估精选数据
        results = evaluate_features(
            features_file=args.features_file,
            curated_indices_file=args.curated_indices_file,
            use_random=False,
            random_seed=args.random_seed,
            n_neighbors=args.n_neighbors
        )
        
        if results:
            print("\n" + "="*60)
            print("EVALUATION RESULTS")
            print("="*60)
            for key, value in results.items():
                if value is not None:
                    print(f"{key}: {value}")


if __name__ == "__main__":
    main()


