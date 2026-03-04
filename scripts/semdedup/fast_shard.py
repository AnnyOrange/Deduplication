#!/usr/bin/env python3
"""
High-Performance SemDeDup - OS Level Isolation Mode
Running 8 independent processes to bypass PyTorch/CUDA multiprocessing bugs.
"""
import argparse, os, json, torch
import numpy as np
from tqdm import tqdm
from datetime import datetime

def get_args():
    parser = argparse.ArgumentParser()
    # 核心参数
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--paths_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    
    # 算法参数
    parser.add_argument("--n_clusters", type=int, default=50000)
    parser.add_argument("--eps_list", type=str, default="0.015")
    parser.add_argument("--max_cluster_size", type=int, default=40000)
    parser.add_argument("--dedup_version", type=str, default="v1", choices=["v1", "v2"])
    
    # 分片控制 (OS Isolation)
    parser.add_argument("--rank", type=int, default=0, help="Current GPU/Shard ID")
    parser.add_argument("--total_shards", type=int, default=8, help="Total number of GPUs")
    parser.add_argument("--merge_only", action="store_true", help="Run in merge mode only")
    
    return parser.parse_args()

def run_worker(args):
    """单卡工作模式：只处理属于自己的那一小部分簇"""
    rank = args.rank
    
    # 1. 独立初始化 GPU
    # 使用 CUDA_VISIBLE_DEVICES 隔离更好，或者直接 set_device
    try:
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"
        # 立即测试 Tensor 运算，如果这里报错，说明环境本身有问题
        torch.zeros(1).to(device) @ torch.zeros(1).to(device)
    except Exception as e:
        print(f"[Rank {rank}] Critical: GPU Init failed. {e}")
        return

    print(f"[Rank {rank}] Loading resources...")
    
    # 2. 加载资源 (只读模式，内存占用极小)
    data_mmap = np.load(args.data_path, mmap_mode='r')
    
    # 确保 Checkpoints 存在
    c_file = os.path.join(args.output_dir, "centroids.npy")
    id_file = os.path.join(args.output_dir, "cluster_ids.npy")
    if not (os.path.exists(c_file) and os.path.exists(id_file)):
        raise FileNotFoundError("Run K-Means first! (centroids.npy/cluster_ids.npy missing)")

    centroids = torch.from_numpy(np.load(c_file)).to(device)
    cluster_ids_all = np.load(id_file)
    
    # 3. 认领任务
    unique_clusters = np.unique(cluster_ids_all)
    # 取模分配：GPU 0 处理 0, 8, 16...; GPU 1 处理 1, 9, 17...
    my_clusters = [c for c in unique_clusters if c % args.total_shards == rank]
    print(f"[Rank {rank}] Claimed {len(my_clusters)} clusters.")

    # 4. 循环处理
    eps_list = [float(x) for x in args.eps_list.split(',')]
    local_results = {eps: [] for eps in eps_list}
    
    for cid in tqdm(my_clusters, desc=f"GPU {rank}", position=rank, leave=False):
        indices = np.where(cluster_ids_all == cid)[0]
        if len(indices) <= 1: continue
        
        if len(indices) > args.max_cluster_size:
            indices = np.random.choice(indices, args.max_cluster_size, replace=False)
        
        try:
            # 加载 -> 运算 -> 释放
            embs = torch.from_numpy(data_mmap[indices].astype(np.float32)).to(device)
            embs = embs / (embs.norm(dim=1, keepdim=True) + 1e-10)
            
            c_norm = centroids[cid] / (centroids[cid].norm() + 1e-10)
            sim_to_center = embs @ c_norm
            sort_idx = torch.argsort(sim_to_center) 
            indices, embs = indices[sort_idx.cpu()], embs[sort_idx]
            
            sim_matrix = embs @ embs.T
            
            for eps in eps_list:
                thresh = 1 - eps
                if args.dedup_version == "v1":
                    mask = torch.triu(sim_matrix, diagonal=1).max(dim=0)[0] > thresh
                    local_results[eps].extend(indices[mask.cpu().numpy()].tolist())
                else:
                    keep_mask = torch.ones(len(indices), dtype=torch.bool, device=device)
                    for i in range(1, len(indices)):
                        valid_sims = sim_matrix[i, :i][keep_mask[:i]]
                        if valid_sims.numel() > 0 and valid_sims.max() > thresh:
                            keep_mask[i] = False
                    local_results[eps].extend(indices[~keep_mask.cpu()].tolist())
                    
        except RuntimeError as e:
            if "out of memory" in str(e):
                torch.cuda.empty_cache()
            else:
                print(f"[Rank {rank}] Error cluster {cid}: {e}")

    # 5. 保存分片结果
    save_path = os.path.join(args.output_dir, f"shard_{rank}.pt")
    torch.save(local_results, save_path)
    print(f"[Rank {rank}] Done. Saved to {save_path}")


def run_merge(args):
    """合并模式：把所有分片结果拼起来"""
    print("Merging results...")
    eps_list = [float(x) for x in args.eps_list.split(',')]
    all_to_remove = {eps: set() for eps in eps_list}
    
    # 读取所有分片
    for r in range(args.total_shards):
        p_file = os.path.join(args.output_dir, f"shard_{r}.pt")
        if os.path.exists(p_file):
            print(f"Loading {p_file}...")
            part = torch.load(p_file)
            for eps in eps_list:
                all_to_remove[eps].update(part[eps])
        else:
            print(f"Warning: Missing shard {r}!")

    # 写入最终结果
    print(f"Loading original paths from {args.paths_file}...")
    data_mmap = np.load(args.data_path, mmap_mode='r')
    n_samples = data_mmap.shape[0]
    
    if args.paths_file:
        with open(args.paths_file) as f:
            paths = [line.rstrip() for line in f]
        if len(paths) > n_samples: paths = paths[:n_samples]
    else:
        paths = [str(i) for i in range(n_samples)]

    stats = {"total": n_samples, "timestamp": str(datetime.now())}
    
    for eps in eps_list:
        remove_set = all_to_remove[eps]
        keep_mask = np.ones(n_samples, dtype=bool)
        if remove_set:
            keep_mask[list(remove_set)] = False
            
        n_kept = int(keep_mask.sum())
        out_name = os.path.join(args.output_dir, f"kept_paths_eps{eps}.txt")
        print(f"Writing {out_name} (Kept: {n_kept})...")
        
        with open(out_name, 'w') as f:
            for i, p in enumerate(paths):
                if keep_mask[i]:
                    f.write(f"{p}\n")
        stats[f"eps_{eps}"] = {"kept": n_kept, "removed": len(remove_set)}
        
    with open(os.path.join(args.output_dir, "stats.json"), 'w') as f:
        json.dump(stats, f, indent=2)
    print("All Done!")

if __name__ == "__main__":
    args = get_args()
    if args.merge_only:
        run_merge(args)
    else:
        run_worker(args)