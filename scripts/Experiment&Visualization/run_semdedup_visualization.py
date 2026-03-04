#!/usr/bin/env python3
"""
SemDeDup 可视化工作流 - 完整流程

这个脚本整合了采样、可视化和 SemDeDup 的完整流程，帮助您：
1. 从大规模特征中采样实验数据
2. 可视化重复对，帮助确定合适的 epsilon 阈值
3. 运行 SemDeDup 去重

用法:
    # 步骤1: 采样实验数据
    python scripts/run_semdedup_visualization.py \
        --mode sample \
        --source_dir /mnt/huawei_deepcad/siglip2_features \
        --output_dir ./experiment_data
    
    # 步骤2: 可视化重复对（测试不同 epsilon）
    python scripts/run_semdedup_visualization.py \
        --mode visualize \
        --features ./experiment_data/mini_features.npy \
        --paths ./experiment_data/mini_paths.json \
        --epsilon 0.95 \
        --output_dir ./vis_results
"""

import argparse
import os
import sys
import subprocess


def run_sample(args):
    """运行采样步骤"""
    script_path = os.path.join(os.path.dirname(__file__), "sample_experiment_data.py")
    cmd = [
        sys.executable, script_path,
        "--source_dir", args.source_dir,
        "--output_dir", args.output_dir,
        "--max_shards", str(args.max_shards),
        "--max_samples", str(args.max_samples),
        "--seed", str(args.seed)
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd)


def run_visualize(args):
    """运行可视化步骤"""
    script_path = os.path.join(os.path.dirname(__file__), "visualize_duplicates.py")
    cmd = [
        sys.executable, script_path,
        "--features", args.features,
        "--paths", args.paths,
        "--output_dir", args.output_dir,
        "--epsilon", str(args.epsilon),
        "--max_examples", str(args.max_examples),
    ]
    
    if args.n_clusters:
        cmd.extend(["--n_clusters", str(args.n_clusters)])
    if args.use_gpu:
        cmd.append("--use_gpu")
    
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd)


def main():
    parser = argparse.ArgumentParser(description="SemDeDup Visualization Workflow")
    parser.add_argument("--mode", type=str, choices=['sample', 'visualize', 'all'],
                       required=True, help="Mode: sample, visualize, or all")
    
    # 采样参数
    parser.add_argument("--source_dir", type=str, default=None,
                       help="Source directory for sampling (required for sample mode)")
    parser.add_argument("--max_shards", type=int, default=50,
                       help="Max shards to sample")
    parser.add_argument("--max_samples", type=int, default=100000,
                       help="Max samples to collect")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    # 可视化参数
    parser.add_argument("--features", type=str, default=None,
                       help="Path to features .npy file (required for visualize mode)")
    parser.add_argument("--paths", type=str, default=None,
                       help="Path to paths .json file (required for visualize mode)")
    parser.add_argument("--epsilon", type=float, default=0.95,
                       help="Similarity threshold")
    parser.add_argument("--max_examples", type=int, default=100,
                       help="Max duplicate pairs to save")
    parser.add_argument("--n_clusters", type=int, default=None,
                       help="Number of clusters for K-Means")
    parser.add_argument("--use_gpu", action="store_true",
                       help="Use GPU for similarity computation")
    
    # 输出目录
    parser.add_argument("--output_dir", type=str, default="./experiment_data",
                       help="Output directory")
    
    args = parser.parse_args()
    
    if args.mode == 'sample':
        if not args.source_dir:
            print("Error: --source_dir is required for sample mode")
            return
        run_sample(args)
    
    elif args.mode == 'visualize':
        if not args.features or not args.paths:
            print("Error: --features and --paths are required for visualize mode")
            return
        run_visualize(args)
    
    elif args.mode == 'all':
        if not args.source_dir:
            print("Error: --source_dir is required for 'all' mode")
            return
        
        # 先采样
        print("=" * 60)
        print("Step 1: Sampling experiment data")
        print("=" * 60)
        run_sample(args)
        
        # 然后可视化
        features_path = os.path.join(args.output_dir, "mini_features.npy")
        paths_path = os.path.join(args.output_dir, "mini_paths.json")
        
        if not os.path.exists(features_path) or not os.path.exists(paths_path):
            print("Error: Sampling failed or output files not found")
            return
        
        print("\n" + "=" * 60)
        print("Step 2: Visualizing duplicates")
        print("=" * 60)
        
        # 更新参数
        args.features = features_path
        args.paths = paths_path
        args.output_dir = os.path.join(args.output_dir, "vis_results")
        
        run_visualize(args)
        
        print("\n" + "=" * 60)
        print("Done! Check the visualization results in:")
        print(f"  {args.output_dir}/duplicates_eps_{args.epsilon:.3f}/")
        print("=" * 60)


if __name__ == "__main__":
    main()


