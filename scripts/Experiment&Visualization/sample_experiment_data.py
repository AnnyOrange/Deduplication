#!/usr/bin/env python3
"""
从特征提取结果中采样数据用于实验和可视化

用法:
    python scripts/sample_experiment_data.py \
        --source_dir /mnt/huawei_deepcad/siglip2_features \
        --output_dir ./experiment_data \
        --max_shards 50 \
        --max_samples 100000
"""

import numpy as np
import glob
import os
import random
import json
import argparse
from tqdm import tqdm


def get_output_filename(json_path: str) -> str:
    """生成输出文件名，与 actors.py 中的逻辑保持一致"""
    shard_name = os.path.splitext(os.path.basename(json_path))[0]
    return f"features_{shard_name}.npy"


def main():
    parser = argparse.ArgumentParser(description="Sample experiment data from feature extraction results")
    parser.add_argument("--source_dir", type=str, required=True,
                       help="Directory containing feature files (e.g., siglip2_features)")
    parser.add_argument("--output_dir", type=str, default="./experiment_data",
                       help="Output directory for sampled data")
    parser.add_argument("--max_shards", type=int, default=50,
                       help="Maximum number of shards to sample")
    parser.add_argument("--max_samples", type=int, default=100000,
                       help="Maximum number of samples to collect")
    parser.add_argument("--samples_per_shard", type=int, default=3000,
                       help="Maximum number of samples to sample from each shard (default: 3000)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    output_feats = os.path.join(args.output_dir, "mini_features.npy")
    output_paths = os.path.join(args.output_dir, "mini_paths.json")
    
    # 1. 寻找所有的特征文件
    print(f"Searching for .npy files in {args.source_dir}...")
    npy_pattern = os.path.join(args.source_dir, "**/features_*.npy")
    npy_files = sorted(glob.glob(npy_pattern, recursive=True))
    
    if not npy_files:
        print(f"Error: No feature files found in {args.source_dir}!")
        print(f"Pattern used: {npy_pattern}")
        return
    
    print(f"Found {len(npy_files)} feature files")
    
    # 随机采样 shard（第一级采样：文件级别）
    # 使用 random.sample() 无放回随机选择 max_shards 个 shard 文件
    selected_shards = random.sample(npy_files, min(len(npy_files), args.max_shards))
    print(f"Selected {len(selected_shards)} shards for experiment")
    print(f"  Sampling strategy: max {args.samples_per_shard} samples per shard")
    
    all_feats = []
    all_paths = []
    
    for npy_path in tqdm(selected_shards, desc="Loading Shards"):
        try:
            # 推导对应的 txt 路径文件
            dirname = os.path.dirname(npy_path)
            basename = os.path.basename(npy_path)
            
            # 尝试两种命名格式
            # 格式1: features_task_xxx.npy <-> valid_paths_task_xxx.txt
            txt_basename = basename.replace("features_", "valid_paths_").replace(".npy", ".txt")
            txt_path = os.path.join(dirname, txt_basename)
            
            # 格式2: features_xxx.npy <-> valid_paths_xxx.txt (如果格式1不存在)
            if not os.path.exists(txt_path):
                txt_path = npy_path.replace(".npy", ".txt")
            
            if not os.path.exists(txt_path):
                print(f"Warning: Path file not found for {basename}, skipping.")
                continue
            
            # 加载特征
            feats = np.load(npy_path)
            if len(feats.shape) == 1:
                feats = feats.reshape(1, -1)
            
            # 加载路径
            with open(txt_path, 'r') as f:
                paths = [line.strip() for line in f.readlines() if line.strip()]
            
            # 校验数量一致性
            if len(feats) != len(paths):
                print(f"Warning: Size mismatch in {basename} ({len(feats)} vs {len(paths)}), skipping.")
                continue
            
            # 每个 shard 内采样：如果超过 samples_per_shard，随机采样
            n_samples_in_shard = len(feats)
            if n_samples_in_shard > args.samples_per_shard:
                # 随机选择 samples_per_shard 个样本
                indices = np.random.choice(n_samples_in_shard, args.samples_per_shard, replace=False)
                feats = feats[indices]
                paths = [paths[i] for i in indices]
            
            all_feats.append(feats)
            all_paths.extend(paths)
            
            # 如果已经达到最大样本数，提前停止
            if len(all_paths) >= args.max_samples:
                print(f"Reached max_samples ({args.max_samples}), stopping early.")
                break
                
        except Exception as e:
            print(f"Error processing {npy_path}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not all_feats:
        print("No valid data loaded.")
        return
    
    # 合并特征
    print(f"\nConcatenating {len(all_feats)} feature arrays...")
    mini_feats = np.concatenate(all_feats, axis=0)
    
    # 最终采样（如果超过最大样本数）：从所有 shard 的样本中随机选择
    # 使用 np.random.choice() 无放回随机选择 max_samples 个样本
    if len(mini_feats) > args.max_samples:
        print(f"Final sampling: selecting {args.max_samples} from {len(mini_feats)} samples...")
        indices = np.random.choice(len(mini_feats), args.max_samples, replace=False)
        mini_feats = mini_feats[indices]
        all_paths = [all_paths[i] for i in indices]
    
    print(f"Saving {len(all_paths)} samples...")
    print(f"  Features shape: {mini_feats.shape}")
    print(f"  Feature dtype: {mini_feats.dtype}")
    
    # 保存
    np.save(output_feats, mini_feats)
    with open(output_paths, 'w') as f:
        json.dump(all_paths, f, indent=2)
    
    print(f"\nDone!")
    print(f"  Features: {output_feats}")
    print(f"  Paths: {output_paths}")


if __name__ == "__main__":
    main()

