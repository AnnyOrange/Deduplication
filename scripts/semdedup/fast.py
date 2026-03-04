#!/usr/bin/env python3
"""
High-Performance SemDeDup Pipeline (Optimized for 100M+ Scale)
Features: GPU K-Means, HNSW Indexing, Vectorized V2 Algorithm
"""
import argparse, os, json, torch, faiss
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--paths_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--n_clusters", type=int, default=50000)
    parser.add_argument("--train_ratio", type=float, default=0.05) # Reduced for speed
    parser.add_argument("--eps_list", type=str, default="0.01")
    parser.add_argument("--batch_size", type=int, default=50000)
    parser.add_argument("--max_cluster_size", type=int, default=50000)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--dedup_version", type=str, default="v2", choices=["v1", "v2"])
    return parser.parse_args()

def process_cluster_batch(cluster_ids_batch, data_path, cluster_ids_all, eps_list, max_cluster_size, gpu_id, centroids_path, dedup_version):
    # Setup Device
    device = f"cuda:{gpu_id}" if (torch.cuda.is_available() and gpu_id >= 0) else "cpu"
    data_mmap = np.load(data_path, mmap_mode='r')
    centroids = torch.from_numpy(np.load(centroids_path)).to(device)
    results = {eps: [] for eps in eps_list}

    for cid in cluster_ids_batch:
        indices = np.where(cluster_ids_all == cid)[0]
        if len(indices) <= 1: continue
        # Sub-sample giant clusters to prevent OOM
        if len(indices) > max_cluster_size:
            indices = np.random.choice(indices, max_cluster_size, replace=False)
        
        # Load Data & Normalize
        embs = torch.from_numpy(data_mmap[indices].astype(np.float32)).to(device)
        embs = embs / (embs.norm(dim=1, keepdim=True) + 1e-10)
        
        # Sort by distance to centroid (Hard negatives first)
        c_norm = centroids[cid] / (centroids[cid].norm() + 1e-10)
        sim_to_center = embs @ c_norm
        sort_idx = torch.argsort(sim_to_center) # Ascending: furthest first
        indices, embs = indices[sort_idx.cpu()], embs[sort_idx]
        
        # Compute Similarity Matrix
        sim_matrix = embs @ embs.T
        
        for eps in eps_list:
            thresh = 1 - eps
            if dedup_version == "v1":
                # V1: Aggressive - remove if sim to ANY previous sample > thresh
                # Using upper triangle max (vectorized)
                mask = torch.triu(sim_matrix, diagonal=1).max(dim=0)[0] > thresh
                results[eps].extend(indices[mask.cpu().numpy()].tolist())
            else:
                # V2: Conservative - remove only if sim to a KEPT sample > thresh
                # Vectorized iterative check
                keep_mask = torch.ones(len(indices), dtype=torch.bool, device=device)
                # Loop is unavoidable for V2 logic, but matrix ops speed it up
                # We check rows in blocks to reduce python loop overhead if possible, 
                # but simple row-by-row with vector check is robust.
                for i in range(1, len(indices)):
                    # Check against all PREVIOUS samples that are currently MARKED AS KEPT
                    # sim_matrix[i, :i] is row i up to diagonal
                    # keep_mask[:i] filters for only kept samples
                    valid_sims = sim_matrix[i, :i][keep_mask[:i]]
                    if valid_sims.numel() > 0 and valid_sims.max() > thresh:
                        keep_mask[i] = False
                
                results[eps].extend(indices[~keep_mask.cpu()].tolist())
                
    return results

def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    eps_list = [float(x) for x in args.eps_list.split(',')]
    
    # 1. Load Data Info
    print(f"Loading data from {args.data_path}...")
    data_mmap = np.load(args.data_path, mmap_mode='r')
    n_samples, dim = data_mmap.shape
    
    # Load paths efficiently
    if args.paths_file:
        with open(args.paths_file) as f:
            paths = [line.rstrip() for line in f]
        paths = paths[:n_samples] # Truncate if mismatch
    else:
        paths = [str(i) for i in range(n_samples)]

    # 2. GPU K-Means & HNSW Assignment (支持断点续传)
    c_file = os.path.join(args.output_dir, "centroids.npy")
    id_file = os.path.join(args.output_dir, "cluster_ids.npy")
    
    # 检查是否可以完全跳过
    if os.path.exists(c_file) and os.path.exists(id_file):
        print("Loading existing centroids and cluster_ids...")
        cluster_ids = np.load(id_file)
    else:
        # Step 2a: K-Means 训练 (支持复用已有 centroids)
        if os.path.exists(c_file):
            print(f"[Resume] Loading existing centroids from {c_file}")
            centroids = np.load(c_file)
        else:
            print(f"Training K-Means (k={args.n_clusters}) on GPU...")
            train_num = min(1_000_000, int(n_samples * args.train_ratio))
            train_idx = np.random.choice(n_samples, train_num, replace=False)
            train_data = data_mmap[train_idx].astype(np.float32)
            train_data /= (np.linalg.norm(train_data, axis=1, keepdims=True) + 1e-10)
            
            # FAISS GPU K-Means
            kmeans = faiss.Kmeans(dim, args.n_clusters, niter=15, verbose=True, spherical=True, gpu=True)
            kmeans.train(train_data)
            centroids = kmeans.centroids
            np.save(c_file, centroids)
            print(f"[Saved] Centroids -> {c_file}")
        
        # Step 2b: 聚类分配 (从 centroids 开始)
        print("Building HNSW Index for fast assignment...")
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 40 
        
        cents = centroids.copy()
        cents /= (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-10)
        index.add(cents)
        
        print("Assigning clusters...")
        cluster_ids = np.zeros(n_samples, dtype=np.int32)
        for i in tqdm(range(0, n_samples, args.batch_size)):
            end = min(i + args.batch_size, n_samples)
            batch = data_mmap[i:end].astype(np.float32)
            batch /= (np.linalg.norm(batch, axis=1, keepdims=True) + 1e-10)
            
            _, labels = index.search(batch, 1)
            cluster_ids[i:end] = labels.flatten()
            
        np.save(id_file, cluster_ids)
        print(f"[Saved] Cluster IDs -> {id_file}")

    # 3. Parallel Deduplication
    unique_c = np.unique(cluster_ids)
    num_workers = min(args.num_gpus, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    # Distribute clusters evenly
    c_batches = np.array_split(unique_c, num_workers)
    
    print(f"Running SemDeDup ({args.dedup_version}) on {num_workers} GPUs...")
    all_to_remove = {eps: set() for eps in eps_list}
    
    # Use spawn to avoid CUDA initialization errors in subprocesses
    ctx = torch.multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
        futures = []
        for i, batch in enumerate(c_batches):
            if len(batch) == 0: continue
            futures.append(executor.submit(
                process_cluster_batch, 
                batch.tolist(), args.data_path, cluster_ids, eps_list, 
                args.max_cluster_size, i, c_file, args.dedup_version
            ))
            
        for fut in tqdm(futures, desc="Processing Batches"):
            res = fut.result()
            for eps in eps_list:
                all_to_remove[eps].update(res[eps])

    # 4. Save Results
    stats = {"total": n_samples, "processed_at": str(datetime.now())}
    for eps in eps_list:
        remove_set = all_to_remove[eps]
        # Boolean mask is faster for writing
        keep_mask = np.ones(n_samples, dtype=bool)
        if remove_set:
            keep_mask[list(remove_set)] = False
        
        n_kept = int(keep_mask.sum())
        out_name = os.path.join(args.output_dir, f"kept_paths_eps{eps}.txt")
        print(f"Writing {out_name} (Kept: {n_kept}, Removed: {len(remove_set)})...")
        
        with open(out_name, 'w') as f:
            for i, p in enumerate(paths):
                if keep_mask[i]:
                    f.write(f"{p}\n")
        
        stats[f"eps_{eps}"] = {"kept": n_kept, "removed": len(remove_set)}

    with open(os.path.join(args.output_dir, "stats.json"), 'w') as f:
        json.dump(stats, f, indent=2)
    print("Done!")

if __name__ == "__main__":
    from datetime import datetime
    main()