#!/usr/bin/env python3
"""
简化版 SemDeDup 流水线
=======================

一个脚本完成所有步骤：
1. K-Means 聚类（采样训练，低内存）
2. 分配聚类标签
3. 聚类内相似度计算
4. 标记重复样本
5. 提取去重结果

特点：
- 支持 faiss-cpu 或 sklearn（不需要 faiss-gpu）
- 低内存模式（mmap）
- 分批处理，不会 OOM
- 断点续传
- 多 GPU 并行处理聚类去重

完整流程（与你的数据流程配合）：
    1. smart_sharding/sharding_slfm.py  → 生成 JSON shards (包含 path + frame_idx)
    2. feature_extraction/main.py       → 提取 SigLIP2 特征 (features_*.npy + valid_paths_*.txt)
    3. merge_fe.py                      → 合并成 slfm_all_features.npy + slfm_all_paths.txt
    4. 本脚本                            → SemDeDup 去重 → kept_paths_eps{X}.txt

用法：
    python scripts/run_semdedup_simple.py \
        --data_path /mnt/huawei_deepcad/largedata_npy/SLFM_MERGED/slfm_all_features.npy \
        --paths_file /mnt/huawei_deepcad/largedata_npy/SLFM_MERGED/slfm_all_paths.txt \
        --output_dir ./output/semdedup_slfm \
        --n_clusters 10000 \
        --eps_list 0.1,0.2,0.3,0.4,0.5 \
        --num_gpus 4
"""

import argparse
import numpy as np
import os
import pickle
import time
from tqdm import tqdm
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

# 尝试导入 faiss
try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    from sklearn.cluster import MiniBatchKMeans

import torch


def set_num_threads(n_threads):
    """设置各个库的线程数"""
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n_threads)
    
    if HAS_FAISS:
        faiss.omp_set_num_threads(n_threads)
    
    torch.set_num_threads(n_threads)


def get_args():
    parser = argparse.ArgumentParser(description="Simple SemDeDup Pipeline")
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to merged features .npy file")
    parser.add_argument("--paths_file", type=str, default=None,
                       help="Path to paths .txt file (one path per line). If None, will use indices.")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory")
    parser.add_argument("--n_clusters", type=int, default=10000,
                       help="Number of K-Means clusters")
    parser.add_argument("--train_ratio", type=float, default=0.05,
                       help="Ratio of data for K-Means training (default: 5%%)")
    parser.add_argument("--eps", type=float, default=0.03,
                       help="Epsilon threshold for dedup (default: 0.3). Higher = more aggressive pruning.")
    parser.add_argument("--eps_list", type=str, default=None,
                       help="Comma-separated list of eps values (e.g., '0.1,0.2,0.3')")
    parser.add_argument("--batch_size", type=int, default=50000,
                       help="Batch size for cluster assignment")
    parser.add_argument("--max_cluster_size", type=int, default=50000,
                       help="Max cluster size for pairwise similarity (larger clusters are sampled)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_kmeans", action="store_true",
                       help="Skip K-Means if already done")
    parser.add_argument("--skip_dedup", action="store_true",
                       help="Skip dedup if already done, only extract")
    parser.add_argument("--num_gpus", type=int, default=1,
                       help="Number of GPUs to use for dedup (default: 1)")
    parser.add_argument("--num_threads", type=int, default=None,
                       help="Number of CPU threads for K-Means (default: all cores)")
    parser.add_argument("--dedup_version", type=str, default="v1", choices=["v1", "v2"],
                       help="Dedup algorithm version: v1=original SemDeDup (aggressive), v2=conservative (keep more)")
    return parser.parse_args()


def process_cluster_batch(args_tuple):
    """
    处理一批聚类（用于多进程/多GPU并行）
    支持 v1（原始 SemDeDup）和 v2（保守版）两种逻辑
    """
    (cluster_ids_batch, data_path, cluster_ids_all, eps_list, 
     max_cluster_size, gpu_id, total_samples, centroids_path, dedup_version) = args_tuple
    
    # 设置 GPU
    if torch.cuda.is_available() and gpu_id >= 0:
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
    else:
        device = "cpu"
    
    # 加载数据（mmap）
    data_mmap = np.load(data_path, mmap_mode='r')
    centroids = np.load(centroids_path)
    
    # 结果
    results = {eps: {} for eps in eps_list}  # {eps: {global_idx: should_remove}}
    
    for cluster_id in cluster_ids_batch:
        cluster_mask = cluster_ids_all == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        cluster_size = len(cluster_indices)
        
        if cluster_size <= 1:
            continue
        
        # 如果聚类太大，采样
        if cluster_size > max_cluster_size:
            sample_indices = np.random.choice(cluster_size, max_cluster_size, replace=False)
            cluster_indices = cluster_indices[sample_indices]
            cluster_size = len(cluster_indices)
        
        # 加载聚类中的特征
        cluster_embs = data_mmap[cluster_indices].astype(np.float32)
        cluster_embs_tensor = torch.tensor(cluster_embs, device=device)
        
        # 归一化
        cluster_embs_norm = cluster_embs_tensor / (cluster_embs_tensor.norm(dim=1, keepdim=True) + 1e-10)
        
        # 计算到聚类中心的距离，按距离排序（从远到近，保留 hard examples）
        centroid = torch.tensor(centroids[cluster_id], device=device)
        centroid = centroid / (centroid.norm() + 1e-10)
        cos_sim_to_center = (cluster_embs_norm @ centroid).cpu().numpy()
        
        # 从远（低相似度）到近（高相似度）排序
        sorted_order = np.argsort(cos_sim_to_center)
        
        # 重新排列
        cluster_indices_sorted = cluster_indices[sorted_order]
        cluster_embs_sorted = cluster_embs_norm[sorted_order]
        
        # 计算成对相似度矩阵
        sim_matrix = (cluster_embs_sorted @ cluster_embs_sorted.T).cpu().numpy()
        
        if dedup_version == "v1":
            # V1: 原始 SemDeDup
            sim_matrix_torch = torch.tensor(sim_matrix, device=device)
            sim_matrix_torch.fill_diagonal_(0.0)
            triu_sim = torch.triu(sim_matrix_torch, diagonal=1)
            max_sim = torch.max(triu_sim, dim=0)[0].cpu().numpy()
            
            for eps in eps_list:
                threshold = 1 - eps
                to_remove = max_sim > threshold
                for idx, global_idx in enumerate(cluster_indices_sorted):
                    if to_remove[idx]:
                        results[eps][int(global_idx)] = True
            
            del sim_matrix_torch, triu_sim
        else:
            # V2: 保守版
            for eps in eps_list:
                threshold = 1 - eps
                kept_mask = np.ones(cluster_size, dtype=bool)
                
                for i in range(cluster_size):
                    if not kept_mask[i]:
                        continue
                    for j in range(i):
                        if kept_mask[j] and sim_matrix[i, j] > threshold:
                            kept_mask[i] = False
                            break
                
                for idx, global_idx in enumerate(cluster_indices_sorted):
                    if not kept_mask[idx]:
                        results[eps][int(global_idx)] = True
        
        del cluster_embs_tensor, cluster_embs_norm, cluster_embs_sorted, sim_matrix
    
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    
    return results


def main():
    args = get_args()
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置 CPU 线程数
    n_threads = args.num_threads if args.num_threads else mp.cpu_count()
    set_num_threads(n_threads)
    
    # 解析 eps_list
    if args.eps_list:
        eps_list = [float(x) for x in args.eps_list.split(',')]
    else:
        eps_list = [args.eps]
    
    # 打印环境信息
    print("=" * 60)
    print("Simple SemDeDup Pipeline")
    print("=" * 60)
    
    if HAS_FAISS:
        print(f"✓ FAISS backend ({n_threads} threads)")
    else:
        print(f"✓ sklearn backend ({n_threads} threads)")
    
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.device_count()} GPU(s)")
        for i in range(torch.cuda.device_count()):
            print(f"    GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("✓ CPU mode")
    
    print(f"\nData: {args.data_path}")
    print(f"Paths: {args.paths_file}")
    print(f"Output: {args.output_dir}")
    print(f"Clusters: {args.n_clusters}")
    print(f"Train ratio: {args.train_ratio*100:.1f}%")
    print(f"Eps list: {eps_list}")
    print(f"Num GPUs for dedup: {args.num_gpus}")
    print(f"CPU threads: {n_threads}")
    print(f"Dedup version: {args.dedup_version} ({'Original SemDeDup - aggressive' if args.dedup_version == 'v1' else 'Conservative - keep more'})")
    print("=" * 60)
    
    # ========== Step 1: 加载数据（mmap 模式）==========
    print("\n[Step 1/5] Loading data (mmap mode)...")
    data_mmap = np.load(args.data_path, mmap_mode='r')
    total_samples, dim = data_mmap.shape
    print(f"  Data shape: {total_samples:,} x {dim}")
    print(f"  Data size: {total_samples * dim * 4 / 1e9:.2f} GB (float32)")
    
    # 加载路径（如果有）
    if args.paths_file and os.path.exists(args.paths_file):
        print(f"  Loading paths from {args.paths_file}...")
        with open(args.paths_file, 'r') as f:
            paths = [line.strip() for line in f]
        if len(paths) != total_samples:
            print(f"  Warning: paths count ({len(paths)}) != samples ({total_samples})")
            paths = paths[:total_samples] if len(paths) > total_samples else \
                    paths + [f"idx_{i}" for i in range(len(paths), total_samples)]
    else:
        print("  No paths file, using indices as paths")
        paths = [f"idx_{i}" for i in range(total_samples)]
    
    # ========== Step 2: K-Means 聚类 ==========
    centroids_file = os.path.join(args.output_dir, "centroids.npy")
    cluster_ids_file = os.path.join(args.output_dir, "cluster_ids.npy")
    
    if args.skip_kmeans and os.path.exists(centroids_file) and os.path.exists(cluster_ids_file):
        print("\n[Step 2/5] Loading existing K-Means results...")
        centroids = np.load(centroids_file)
        cluster_ids = np.load(cluster_ids_file)
    else:
        print("\n[Step 2/5] Training K-Means...")
        
        # 采样训练数据
        n_train = int(total_samples * args.train_ratio)
        print(f"  Sampling {n_train:,} ({args.train_ratio*100:.1f}%) for training...")
        train_indices = np.random.choice(total_samples, n_train, replace=False)
        train_indices.sort()
        train_data = data_mmap[train_indices].astype(np.float32)
        
        # 归一化（余弦相似度需要）
        print("  Normalizing training data...")
        norms = np.linalg.norm(train_data, axis=1, keepdims=True)
        train_data = train_data / (norms + 1e-10)
        
        if HAS_FAISS:
            print(f"  Training K-Means (k={args.n_clusters}) with FAISS...")
            # FAISS K-Means (CPU)
            kmeans = faiss.Kmeans(dim, args.n_clusters, niter=20, verbose=True, 
                                 spherical=True, seed=args.seed)
            kmeans.train(train_data)
            centroids = kmeans.centroids
        else:
            print(f"  Training K-Means (k={args.n_clusters}) with sklearn...")
            kmeans = MiniBatchKMeans(n_clusters=args.n_clusters, batch_size=4096, 
                                    n_init='auto', random_state=args.seed, verbose=1)
            kmeans.fit(train_data)
            centroids = kmeans.cluster_centers_
        
        del train_data
        np.save(centroids_file, centroids)
        print(f"  Centroids saved: {centroids_file}")
        
        # 分配聚类标签
        print("\n[Step 3/5] Assigning cluster labels...")
        cluster_ids = np.zeros(total_samples, dtype=np.int32)
        
        if HAS_FAISS:
            # 使用 FAISS 索引进行快速搜索
            index = faiss.IndexFlatIP(dim)
            # 归一化中心点
            centroids_norm = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-10)
            index.add(centroids_norm.astype(np.float32))
        
        for start_idx in tqdm(range(0, total_samples, args.batch_size), desc="  Assigning"):
            end_idx = min(start_idx + args.batch_size, total_samples)
            batch = data_mmap[start_idx:end_idx].astype(np.float32)
            
            # 归一化
            norms = np.linalg.norm(batch, axis=1, keepdims=True)
            batch = batch / (norms + 1e-10)
            
            if HAS_FAISS:
                _, I = index.search(batch, 1)
                cluster_ids[start_idx:end_idx] = I.flatten()
            else:
                preds = kmeans.predict(batch)
                cluster_ids[start_idx:end_idx] = preds
        
        np.save(cluster_ids_file, cluster_ids)
        print(f"  Cluster IDs saved: {cluster_ids_file}")
    
    # ========== Step 4: SemDeDup（聚类内去重）==========
    dedup_results_file = os.path.join(args.output_dir, "dedup_results.pkl")
    
    if args.skip_dedup and os.path.exists(dedup_results_file):
        print("\n[Step 4/5] Loading existing dedup results...")
        with open(dedup_results_file, 'rb') as f:
            dedup_results = pickle.load(f)
    else:
        print("\n[Step 4/5] Running SemDeDup...")
        
        # 统计每个聚类的大小
        unique_clusters, cluster_counts = np.unique(cluster_ids, return_counts=True)
        print(f"  Clusters: {len(unique_clusters)}")
        print(f"  Cluster sizes: min={cluster_counts.min()}, max={cluster_counts.max()}, "
              f"mean={cluster_counts.mean():.1f}, median={np.median(cluster_counts):.1f}")
        
        # 为每个样本存储：是否应该被移除
        dedup_results = {eps: np.zeros(total_samples, dtype=bool) for eps in eps_list}
        
        # 检测可用 GPU
        num_gpus = min(args.num_gpus, torch.cuda.device_count()) if torch.cuda.is_available() else 0
        if num_gpus > 0:
            print(f"  Using {num_gpus} GPU(s) for dedup")
        else:
            print(f"  Using CPU for dedup")
        
        # 决定并行策略
        if num_gpus > 1:
            # 多 GPU 并行：将聚类分配到不同 GPU
            print(f"  Multi-GPU mode: distributing {len(unique_clusters)} clusters across {num_gpus} GPUs")
            
            # 将聚类分成多个批次
            cluster_batches = [[] for _ in range(num_gpus)]
            for i, cluster_id in enumerate(unique_clusters):
                cluster_batches[i % num_gpus].append(cluster_id)
            
            # 准备参数
            args_list = [
                (batch, args.data_path, cluster_ids, eps_list, 
                 args.max_cluster_size, gpu_id, total_samples, centroids_file, args.dedup_version)
                for gpu_id, batch in enumerate(cluster_batches)
            ]
            
            # 使用多进程（每个进程一个 GPU）
            # 注意：需要用 spawn 方式创建进程以避免 CUDA 问题
            ctx = mp.get_context('spawn')
            with ctx.Pool(num_gpus) as pool:
                results_list = list(tqdm(
                    pool.imap(process_cluster_batch, args_list),
                    total=num_gpus,
                    desc="  Processing GPU batches"
                ))
            
            # 合并结果
            for results in results_list:
                for eps in eps_list:
                    for global_idx, should_remove in results[eps].items():
                        if should_remove:
                            dedup_results[eps][global_idx] = True
        else:
            # 单 GPU 或 CPU：顺序处理
            device = "cuda:0" if num_gpus > 0 else "cpu"
            print(f"  Single device mode: {device}")
            print(f"  Dedup version: {args.dedup_version}")
            
            # 需要加载中心点来排序
            centroids = np.load(centroids_file)
            
            for cluster_id in tqdm(unique_clusters, desc="  Processing clusters"):
                cluster_mask = cluster_ids == cluster_id
                cluster_indices = np.where(cluster_mask)[0]
                cluster_size = len(cluster_indices)
                
                if cluster_size <= 1:
                    continue
                
                # 如果聚类太大，采样
                if cluster_size > args.max_cluster_size:
                    sample_indices = np.random.choice(cluster_size, args.max_cluster_size, replace=False)
                    cluster_indices = cluster_indices[sample_indices]
                    cluster_size = len(cluster_indices)
                
                # 加载聚类中的特征
                cluster_embs = data_mmap[cluster_indices].astype(np.float32)
                cluster_embs_tensor = torch.tensor(cluster_embs, device=device)
                
                # 归一化
                cluster_embs_norm = cluster_embs_tensor / (cluster_embs_tensor.norm(dim=1, keepdim=True) + 1e-10)
                
                # 计算到聚类中心的距离，按距离排序（从远到近，保留 hard examples）
                centroid = torch.tensor(centroids[cluster_id], device=device)
                centroid = centroid / (centroid.norm() + 1e-10)
                cos_sim_to_center = (cluster_embs_norm @ centroid).cpu().numpy()
                
                # 从远（低相似度）到近（高相似度）排序
                sorted_order = np.argsort(cos_sim_to_center)
                
                # 重新排列样本和索引
                cluster_indices_sorted = cluster_indices[sorted_order]
                cluster_embs_sorted = cluster_embs_norm[sorted_order]
                
                # 计算成对相似度矩阵（排序后的）
                sim_matrix = (cluster_embs_sorted @ cluster_embs_sorted.T).cpu().numpy()
                
                if args.dedup_version == "v1":
                    # ===== V1: 原始 SemDeDup 逻辑 =====
                    # 使用上三角矩阵，样本 j 和所有索引 < j 的样本比较（不管是否被移除）
                    sim_matrix_torch = torch.tensor(sim_matrix, device=device)
                    sim_matrix_torch.fill_diagonal_(0.0)
                    triu_sim = torch.triu(sim_matrix_torch, diagonal=1)
                    
                    # 对每列取最大值：max_sim[j] = 样本 j 与所有之前样本的最大相似度
                    max_sim = torch.max(triu_sim, dim=0)[0].cpu().numpy()
                    
                    for eps in eps_list:
                        threshold = 1 - eps
                        to_remove = max_sim > threshold
                        for idx, global_idx in enumerate(cluster_indices_sorted):
                            if to_remove[idx]:
                                dedup_results[eps][global_idx] = True
                    
                    del sim_matrix_torch, triu_sim
                
                else:
                    # ===== V2: 保守版逻辑 =====
                    # 样本 j 只和已保留的样本比较
                    for eps in eps_list:
                        threshold = 1 - eps
                        kept_mask = np.ones(cluster_size, dtype=bool)
                        
                        for i in range(cluster_size):
                            if not kept_mask[i]:
                                continue
                            
                            # 只和之前已保留的样本比较
                            for j in range(i):
                                if kept_mask[j] and sim_matrix[i, j] > threshold:
                                    kept_mask[i] = False
                                    break
                        
                        # 标记需要移除的样本
                        for idx, global_idx in enumerate(cluster_indices_sorted):
                            if not kept_mask[idx]:
                                dedup_results[eps][global_idx] = True
                
                del cluster_embs_tensor, cluster_embs_norm, cluster_embs_sorted, sim_matrix
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        
        # 保存结果
        with open(dedup_results_file, 'wb') as f:
            pickle.dump(dedup_results, f)
        print(f"  Dedup results saved: {dedup_results_file}")
    
    # ========== Step 5: 提取去重后的数据 ==========
    print("\n[Step 5/5] Extracting deduplicated data...")
    
    for eps in eps_list:
        to_remove = dedup_results[eps]
        n_removed = to_remove.sum()
        n_kept = total_samples - n_removed
        
        print(f"\n  Eps={eps}:")
        print(f"    Total: {total_samples:,}")
        print(f"    Removed: {n_removed:,} ({n_removed/total_samples*100:.2f}%)")
        print(f"    Kept: {n_kept:,} ({n_kept/total_samples*100:.2f}%)")
        
        # 保存保留的路径
        kept_paths_file = os.path.join(args.output_dir, f"kept_paths_eps{eps}.txt")
        with open(kept_paths_file, 'w') as f:
            for i, path in enumerate(paths):
                if not to_remove[i]:
                    f.write(f"{path}\n")
        print(f"    Saved: {kept_paths_file}")
        
        # 保存移除的路径
        removed_paths_file = os.path.join(args.output_dir, f"removed_paths_eps{eps}.txt")
        with open(removed_paths_file, 'w') as f:
            for i, path in enumerate(paths):
                if to_remove[i]:
                    f.write(f"{path}\n")
        print(f"    Saved: {removed_paths_file}")
        
        # 保存保留的索引
        kept_indices_file = os.path.join(args.output_dir, f"kept_indices_eps{eps}.npy")
        kept_indices = np.where(~to_remove)[0]
        np.save(kept_indices_file, kept_indices)
        print(f"    Saved: {kept_indices_file}")
    
    # 保存统计信息
    stats = {
        "data_path": args.data_path,
        "total_samples": int(total_samples),
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "created_at": datetime.now().isoformat(),
    }
    for eps in eps_list:
        n_removed = int(dedup_results[eps].sum())
        stats[f"eps_{eps}_removed"] = n_removed
        stats[f"eps_{eps}_kept"] = total_samples - n_removed
        stats[f"eps_{eps}_ratio"] = n_removed / total_samples
    
    import json
    stats_file = os.path.join(args.output_dir, "stats.json")
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\n  Stats saved: {stats_file}")
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()

