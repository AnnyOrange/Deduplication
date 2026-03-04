#!/usr/bin/env python3
"""
可视化重复图片对 - 基于相似度阈值找出重复对并保存对比图片

用法:
    python scripts/visualize_duplicates.py \
        --features ./experiment_data/mini_features.npy \
        --paths ./experiment_data/mini_paths.json \
        --output_dir ./vis_results \
        --epsilon 0.95 \
        --max_examples 100
"""

import argparse
import numpy as np
import torch
import json
import os
import random
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
import shutil
import cv2
import tifffile
import signal
import time
from contextlib import contextmanager


class ImageLoadTimeoutError(Exception):
    pass


@contextmanager
def timeout(seconds):
    """超时上下文管理器（仅限 Unix）"""
    def timeout_handler(signum, frame):
        raise ImageLoadTimeoutError(f"Operation timed out after {seconds} seconds")
    
    # 设置信号处理器
    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(seconds)
    
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def load_image_safe(path: str, frame_idx: int = None, verbose: bool = False, timeout_seconds: int = 30):
    """
    安全加载图片，支持多种格式和 2P 多帧数据
    正确处理 16-bit TIFF 图像
    
    Args:
        path: 图片路径，可能包含 #frame{idx} 后缀
        frame_idx: 如果路径中没有，可以使用这个参数
        verbose: 是否打印详细错误信息
        timeout_seconds: 超时时间（秒），默认30秒
    
    Returns:
        PIL Image 或 None
    """
    try:
        # 使用超时机制（仅限 Unix 系统）
        if hasattr(signal, 'SIGALRM'):
            try:
                with timeout(timeout_seconds):
                    return _load_image_internal(path, frame_idx, verbose)
            except ImageLoadTimeoutError as e:
                if verbose:
                    print(f"  [TIMEOUT] Loading {path} timed out after {timeout_seconds}s")
                return None
        else:
            # Windows 系统不支持 signal.SIGALRM，直接调用
            return _load_image_internal(path, frame_idx, verbose)
    except Exception as e:
        if verbose:
            print(f"  [ERROR] Exception loading {path}: {e}")
        return None


def _load_image_internal(path: str, frame_idx: int = None, verbose: bool = False):
    """内部图像加载函数"""
    try:
        # 处理 2P 数据的 frame 索引
        if "#frame" in path:
            base_path, frame_str = path.rsplit("#frame", 1)
            try:
                frame_idx = int(frame_str)
            except:
                frame_idx = None
        else:
            base_path = path
        
        if not os.path.exists(base_path):
            if verbose:
                print(f"  [WARN] File not found: {base_path}")
            return None
        
        # 尝试读取多帧 TIFF
        if frame_idx is not None:
            try:
                # 检查文件大小，避免读取超大文件
                file_size_mb = os.path.getsize(base_path) / (1024 * 1024)
                if file_size_mb > 500:  # 大于500MB的文件
                    if verbose:
                        print(f"  [WARN] Large TIFF file ({file_size_mb:.1f}MB): {base_path}, this may take a while...")
                
                with tifffile.TiffFile(base_path) as tif:
                    pages = tif.pages
                    if frame_idx < len(pages):
                        # 直接读取指定页面（更高效）
                        img_array = pages[frame_idx].asarray()
                    else:
                        # 需要读取整个文件（可能很慢）
                        if verbose:
                            print(f"  [INFO] Reading entire TIFF file for frame {frame_idx} (file has {len(pages)} pages)")
                        data = tif.asarray()
                        if len(data.shape) == 3:  # (N, H, W)
                            img_array = data[frame_idx]
                        elif len(data.shape) == 4:  # (T, Z, H, W)
                            t, z, h, w = data.shape
                            data_flat = data.reshape(t * z, h, w)
                            img_array = data_flat[frame_idx]
                        else:
                            img_array = data
                    
                    # 正确处理 16-bit 图像
                    if img_array.dtype == np.uint16:
                        # 使用更高效的方式处理大图像
                        if img_array.size > 10_000_000:  # 大于10M像素
                            # 对于超大图像，先缩小再处理
                            scale = np.sqrt(10_000_000 / img_array.size)
                            h, w = img_array.shape[:2]
                            new_h, new_w = int(h * scale), int(w * scale)
                            img_array = cv2.resize(img_array, (new_w, new_h), interpolation=cv2.INTER_AREA)
                        
                        # 16-bit 图像：使用自适应归一化
                        img_max = img_array.max()
                        if img_max > 0:
                            # 如果最大值接近 65535，使用理论最大值；否则使用实际最大值
                            if img_max > 50000:  # 接近满量程
                                img_normalized = img_array.astype(np.float32) / 65535.0
                            else:
                                # 使用 99.9% 百分位数作为归一化基准，避免异常值
                                percentile_99_9 = np.percentile(img_array, 99.9)
                                if percentile_99_9 > 0:
                                    img_normalized = img_array.astype(np.float32) / max(percentile_99_9, img_max)
                                else:
                                    img_normalized = img_array.astype(np.float32) / img_max
                                # 限制在 [0, 1] 范围内
                                img_normalized = np.clip(img_normalized, 0.0, 1.0)
                            
                            img_array = (img_normalized * 255).astype(np.uint8)
                        else:
                            # 全黑图像
                            img_array = img_array.astype(np.uint8)
                    elif img_array.dtype == np.uint8:
                        # 8-bit: 直接使用
                        pass
                    else:
                        # 其他类型：归一化到 [0, 255]
                        if img_array.max() > 0:
                            img_array = (img_array.astype(np.float32) / img_array.max() * 255).astype(np.uint8)
                        else:
                            img_array = img_array.astype(np.uint8)
                    
                    # 转换为 PIL Image
                    if len(img_array.shape) == 2:
                        return Image.fromarray(img_array, mode='L')
                    elif len(img_array.shape) == 3:
                        if img_array.shape[2] == 3:
                            return Image.fromarray(img_array, mode='RGB')
                    if verbose:
                        print(f"  [WARN] Unexpected shape for {path}: {img_array.shape}")
                    return None
            except Exception as e:
                if verbose:
                    print(f"  [ERROR] Failed to read TIFF frame {frame_idx} from {base_path}: {e}")
                return None
        
        # 普通图片读取
        img = cv2.imread(base_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            if verbose:
                print(f"  [WARN] cv2.imread returned None for: {base_path}")
            return None
        
        # 正确处理 16-bit 图像
        if img.dtype == np.uint16:
            # 对于超大图像，先缩小再处理以提高速度
            if img.size > 10_000_000:  # 大于10M像素
                scale = np.sqrt(10_000_000 / img.size)
                h, w = img.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            # 16-bit 图像：使用自适应归一化
            # 使用 99.9% 百分位数避免异常值影响，同时确保图像不会太暗
            img_max = img.max()
            if img_max > 0:
                # 如果最大值接近 65535，使用理论最大值；否则使用实际最大值
                if img_max > 50000:  # 接近满量程
                    img_normalized = img.astype(np.float32) / 65535.0
                else:
                    # 使用 99.9% 百分位数作为归一化基准，避免异常值
                    percentile_99_9 = np.percentile(img, 99.9)
                    if percentile_99_9 > 0:
                        img_normalized = img.astype(np.float32) / max(percentile_99_9, img_max)
                    else:
                        img_normalized = img.astype(np.float32) / img_max
                    # 限制在 [0, 1] 范围内
                    img_normalized = np.clip(img_normalized, 0.0, 1.0)
                
                img = (img_normalized * 255).astype(np.uint8)
            else:
                # 全黑图像
                img = img.astype(np.uint8)
        elif img.dtype == np.uint8:
            # 8-bit: 直接使用
            pass
        else:
            # 其他类型：归一化到 [0, 255]
            if img.max() > 0:
                img = (img.astype(np.float32) / img.max() * 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)
        
        # 处理不同通道数
        if len(img.shape) == 2:
            # 灰度图
            return Image.fromarray(img, mode='L')
        elif len(img.shape) == 3:
            if img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                return Image.fromarray(img, mode='RGB')
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
                return Image.fromarray(img, mode='RGBA')
        
        if verbose:
            print(f"  [WARN] Unexpected image shape for {base_path}: {img.shape}")
        return None
    except Exception as e:
        if verbose:
            print(f"  [ERROR] Exception loading {path}: {e}")
        return None


def get_args():
    parser = argparse.ArgumentParser(description="Visualize duplicate pairs")
    parser.add_argument("--features", type=str, required=True,
                       help="Path to features .npy file")
    parser.add_argument("--paths", type=str, required=True,
                       help="Path to paths .json file")
    parser.add_argument("--output_dir", type=str, default="./vis_results",
                       help="Output directory")
    parser.add_argument("--epsilon", type=float, default=0.95,
                       help="Similarity threshold (0-1). Higher = more strict.")
    parser.add_argument("--max_examples", type=int, default=100,
                       help="Maximum number of duplicate pairs to save images for")
    parser.add_argument("--min_sim", type=float, default=None,
                       help="Minimum similarity to include (default: epsilon). Use to exclude perfect matches, e.g., 0.99")
    parser.add_argument("--exclude_perfect_matches", action="store_true",
                       help="Exclude pairs with similarity = 1.0 (perfect matches)")
    parser.add_argument("--diverse_sampling", action="store_true",
                       help="Sample diverse similarity ranges instead of just top scores")
    parser.add_argument("--n_clusters", type=int, default=None,
                       help="Number of clusters for K-Means (default: auto)")
    parser.add_argument("--batch_size", type=int, default=4096,
                       help="Batch size for K-Means")
    parser.add_argument("--use_gpu", action="store_true",
                       help="Use GPU for similarity computation")
    parser.add_argument("--verbose", action="store_true",
                       help="Print detailed error messages when loading images fails")
    parser.add_argument("--timeout", type=int, default=30,
                       help="Timeout in seconds for loading each image (default: 30)")
    parser.add_argument("--text_only", action="store_true",
                       help="Skip image visualization, only save duplicate pairs to text file")
    
    return parser.parse_args()


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 只有在需要保存图像时才创建图像目录
    if not args.text_only:
        img_save_dir = os.path.join(args.output_dir, f"duplicates_eps_{args.epsilon:.3f}")
        if os.path.exists(img_save_dir):
            shutil.rmtree(img_save_dir)
        os.makedirs(img_save_dir)
    
    print("=" * 60)
    print("Duplicate Visualization Tool")
    print("=" * 60)
    print(f"Features: {args.features}")
    print(f"Paths: {args.paths}")
    print(f"Epsilon (threshold): {args.epsilon}")
    print(f"Output: {args.output_dir}")
    print("-" * 60)
    
    # 1. 加载数据
    print("\n[1/5] Loading data...")
    feats = np.load(args.features)
    with open(args.paths, 'r') as f:
        paths = json.load(f)
    
    if len(feats) != len(paths):
        print(f"Error: Feature count ({len(feats)}) != Path count ({len(paths)})")
        return
    
    print(f"  Loaded {len(feats)} samples")
    print(f"  Feature shape: {feats.shape}")
    print(f"  Feature dtype: {feats.dtype}")
    
    # 归一化特征
    print("\n[2/5] Normalizing features...")
    tensor_feats = torch.tensor(feats, dtype=torch.float32)
    tensor_feats = torch.nn.functional.normalize(tensor_feats, dim=1, p=2)
    
    # 2. K-Means 聚类（加速相似度搜索）
    print("\n[3/5] Clustering (MiniBatchKMeans)...")
    if args.n_clusters is None:
        # 自动设置：平均每簇 100 个样本
        n_clusters = max(100, int(len(feats) / 100))
    else:
        n_clusters = args.n_clusters
    
    print(f"  Using {n_clusters} clusters")
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=args.batch_size,
        n_init='auto',
        random_state=42
    ).fit(tensor_feats.numpy())
    
    labels = torch.tensor(kmeans.labels_)
    print(f"  Clustering complete")
    
    # 3. 计算相似度并找出重复对
    print(f"\n[4/5] Searching for pairs with similarity > {args.epsilon}...")
    
    device = "cuda" if args.use_gpu and torch.cuda.is_available() else "cpu"
    print(f"  Using device: {device}")
    
    tensor_feats = tensor_feats.to(device)
    labels = labels.to(device)
    
    all_sims = []  # 用于画分布图
    duplicate_pairs = []  # (path_a, path_b, score, idx_a, idx_b)
    
    unique_labels = torch.unique(labels)
    
    for label in tqdm(unique_labels, desc="  Processing clusters"):
        indices = (labels == label).nonzero(as_tuple=True)[0]
        if len(indices) < 2:
            continue
        
        # 取出当前簇的特征
        cluster_feats = tensor_feats[indices]
        
        # 计算相似度矩阵
        sim_mat = torch.mm(cluster_feats, cluster_feats.T)
        
        # 收集上三角用于画图
        triu_mask = torch.triu(torch.ones_like(sim_mat), diagonal=1) == 1
        triu_vals = sim_mat[triu_mask]
        if len(triu_vals) > 0:
            all_sims.append(triu_vals.cpu().numpy())
        
        # 寻找超过阈值的 pair
        min_sim = args.min_sim if args.min_sim is not None else args.epsilon
        high_sim_mask = torch.triu(sim_mat, diagonal=1) > min_sim
        
        # 如果排除完全匹配，过滤掉 sim=1.0 的情况
        if args.exclude_perfect_matches:
            perfect_match_mask = torch.triu(sim_mat, diagonal=1) < 1.0 - 1e-6
            high_sim_mask = high_sim_mask & perfect_match_mask
        
        high_sim_indices = high_sim_mask.nonzero(as_tuple=False)
        
        for coord in high_sim_indices:
            i, j = coord[0].item(), coord[1].item()
            score = sim_mat[i, j].item()
            
            # 映射回全局索引
            global_idx_a = indices[i].item()
            global_idx_b = indices[j].item()
            
            duplicate_pairs.append({
                "path_a": paths[global_idx_a],
                "path_b": paths[global_idx_b],
                "score": float(score),
                "idx_a": int(global_idx_a),
                "idx_b": int(global_idx_b)
            })
    
    # 4. 画分布图
    print("\n[5/5] Plotting distribution...")
    if all_sims:
        all_sims_cat = np.concatenate(all_sims)
        
        plt.figure(figsize=(12, 6))
        plt.hist(all_sims_cat, bins=200, log=True, color='skyblue', 
                edgecolor='black', alpha=0.7)
        plt.axvline(x=args.epsilon, color='r', linestyle='--', 
                   linewidth=2, label=f'Threshold {args.epsilon}')
        
        # 统计信息
        mean_sim = all_sims_cat.mean()
        median_sim = np.median(all_sims_cat)
        plt.axvline(x=mean_sim, color='green', linestyle=':', 
                   linewidth=1, label=f'Mean: {mean_sim:.3f}')
        plt.axvline(x=median_sim, color='orange', linestyle=':', 
                   linewidth=1, label=f'Median: {median_sim:.3f}')
        
        plt.xlabel('Cosine Similarity', fontsize=12)
        plt.ylabel('Frequency (log scale)', fontsize=12)
        plt.title(f'Similarity Distribution\n(Threshold: {args.epsilon}, Found {len(duplicate_pairs)} duplicate pairs)', 
                 fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        dist_output = os.path.join(args.output_dir, f"distribution_eps_{args.epsilon:.3f}.png")
        plt.savefig(dist_output, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {dist_output}")
    
    # 5. 保存结果
    if args.text_only:
        print(f"\n[6/6] Saving duplicate pairs to text file...")
    else:
        print(f"\n[6/6] Saving top {args.max_examples} duplicate examples...")
    
    if not duplicate_pairs:
        print("  No duplicate pairs found!")
        return
    
    # 统计相似度分布
    scores = [p['score'] for p in duplicate_pairs]
    print(f"  Total duplicate pairs found: {len(duplicate_pairs):,}")
    print(f"  Similarity range: {min(scores):.4f} - {max(scores):.4f}")
    print(f"  Perfect matches (sim=1.0): {sum(1 for s in scores if abs(s - 1.0) < 1e-6):,}")
    
    # 保存所有重复对到文本文件
    txt_file = os.path.join(args.output_dir, f"duplicate_pairs_eps_{args.epsilon:.3f}.txt")
    print(f"\n  Saving all {len(duplicate_pairs):,} duplicate pairs to: {txt_file}")
    
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write(f"Duplicate Pairs Report\n")
        f.write(f"{'='*80}\n")
        f.write(f"Epsilon (threshold): {args.epsilon}\n")
        f.write(f"Total pairs found: {len(duplicate_pairs):,}\n")
        f.write(f"Similarity range: {min(scores):.4f} - {max(scores):.4f}\n")
        f.write(f"Perfect matches (sim=1.0): {sum(1 for s in scores if abs(s - 1.0) < 1e-6):,}\n")
        f.write(f"{'='*80}\n\n")
        
        # 按相似度排序
        duplicate_pairs_sorted = sorted(duplicate_pairs, key=lambda x: x['score'], reverse=True)
        
        for i, pair in enumerate(duplicate_pairs_sorted, 1):
            f.write(f"Pair #{i}\n")
            f.write(f"  Similarity: {pair['score']:.6f}\n")
            f.write(f"  Index A: {pair['idx_a']}\n")
            f.write(f"  Index B: {pair['idx_b']}\n")
            f.write(f"  Path A: {pair['path_a']}\n")
            f.write(f"  Path B: {pair['path_b']}\n")
            f.write(f"\n")
    
    print(f"  ✓ Saved to: {txt_file}")
    
    # 如果只需要文本输出，直接返回
    if args.text_only:
        print("\n" + "=" * 60)
        print("Summary")
        print("=" * 60)
        print(f"Total samples: {len(feats)}")
        print(f"Duplicate pairs found (> {args.epsilon}): {len(duplicate_pairs)}")
        print(f"Estimated reduction rate: {len(duplicate_pairs) / len(feats) * 100:.2f}%")
        print(f"\nDuplicate pairs saved to: {txt_file}")
        print(f"JSON pairs saved to: {os.path.join(args.output_dir, f'duplicate_pairs_eps_{args.epsilon:.3f}.json')}")
        print("=" * 60)
        return
    
    # 选择要保存的对
    if args.diverse_sampling and len(duplicate_pairs) > args.max_examples:
        # 多样化采样：从不同相似度范围采样
        print("  Using diverse sampling strategy...")
        duplicate_pairs_sorted = sorted(duplicate_pairs, key=lambda x: x['score'], reverse=True)
        
        # 将相似度范围分成几个区间
        min_score = min(scores)
        max_score = max(scores)
        n_bins = min(10, args.max_examples // 10)  # 分成10个区间，每个区间至少10个样本
        samples_per_bin = args.max_examples // n_bins
        
        selected_pairs = []
        for i in range(n_bins):
            bin_min = min_score + (max_score - min_score) * i / n_bins
            bin_max = min_score + (max_score - min_score) * (i + 1) / n_bins
            
            # 找到这个区间的所有对
            bin_pairs = [p for p in duplicate_pairs_sorted if bin_min <= p['score'] <= bin_max]
            
            if bin_pairs:
                # 从这个区间随机采样
                if len(bin_pairs) > samples_per_bin:
                    selected = random.sample(bin_pairs, samples_per_bin)
                else:
                    selected = bin_pairs
                selected_pairs.extend(selected)
        
        # 如果还不够，从剩余的中补充
        if len(selected_pairs) < args.max_examples:
            remaining = [p for p in duplicate_pairs_sorted if p not in selected_pairs]
            needed = args.max_examples - len(selected_pairs)
            selected_pairs.extend(remaining[:needed])
        
        pairs_to_save = selected_pairs[:args.max_examples]
    else:
        # 默认：按相似度从高到低排序，但排除完全匹配
        if args.exclude_perfect_matches:
            filtered_pairs = [p for p in duplicate_pairs if abs(p['score'] - 1.0) > 1e-6]
            if filtered_pairs:
                filtered_pairs.sort(key=lambda x: x['score'], reverse=True)
                pairs_to_save = filtered_pairs[:args.max_examples]
            else:
                print("  Warning: All pairs are perfect matches. Consider lowering epsilon or removing --exclude_perfect_matches")
                pairs_to_save = sorted(duplicate_pairs, key=lambda x: x['score'], reverse=True)[:args.max_examples]
        else:
            pairs_to_save = sorted(duplicate_pairs, key=lambda x: x['score'], reverse=True)[:args.max_examples]
    
    # 确保 pairs_to_save 不超过 max_examples
    pairs_to_save = pairs_to_save[:args.max_examples]
    
    print(f"  Will save {len(pairs_to_save)} image pairs (out of {len(duplicate_pairs):,} total)")
    
    # 显示第一个要处理的图像路径，帮助诊断
    if pairs_to_save:
        first_pair = pairs_to_save[0]
        print(f"  First pair: idx_a={first_pair['idx_a']}, idx_b={first_pair['idx_b']}")
        print(f"    Path A: {first_pair['path_a']}")
        print(f"    Path B: {first_pair['path_b']}")
    
    count = 0
    failed_count = 0
    
    # 尝试加载字体（如果失败则使用默认字体）
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
    except:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
            font_small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 10)
        except:
            font = ImageFont.load_default()
            font_small = ImageFont.load_default()
    
    # 使用自定义的 tqdm 来显示当前处理的路径
    pbar = tqdm(pairs_to_save, desc="  Saving image pairs", total=len(pairs_to_save))
    
    for item in pbar:
        if count >= args.max_examples:
            break
        
        p_a, p_b = item['path_a'], item['path_b']
        score = item['score']
        idx_a = item['idx_a']
        idx_b = item['idx_b']
        
        # 更新进度条显示当前处理的路径
        short_a = os.path.basename(p_a.split('#frame')[0])[:30]
        short_b = os.path.basename(p_b.split('#frame')[0])[:30]
        pbar.set_postfix({
            'idx': f"{idx_a}/{idx_b}",
            'sim': f"{score:.3f}",
            'file': f"{short_a}..."
        })
        
        try:
            # 加载图片（带详细错误信息和超时）
            start_time = time.time()
            img_a = load_image_safe(p_a, verbose=args.verbose, timeout_seconds=args.timeout)
            load_time_a = time.time() - start_time
            
            start_time = time.time()
            img_b = load_image_safe(p_b, verbose=args.verbose, timeout_seconds=args.timeout)
            load_time_b = time.time() - start_time
            
            if args.verbose and (load_time_a > 5 or load_time_b > 5):
                print(f"  [SLOW] Loading took {load_time_a:.1f}s and {load_time_b:.1f}s for idx {idx_a}/{idx_b}")
            
            if img_a is None or img_b is None:
                failed_count += 1
                if args.verbose:
                    print(f"  [SKIP] Failed to load images: idx_a={idx_a}, idx_b={idx_b}")
                    if img_a is None:
                        print(f"    Image A failed: {p_a}")
                    if img_b is None:
                        print(f"    Image B failed: {p_b}")
                continue
            
            # 转换为 RGB（如果是灰度图，转为 RGB）
            if img_a.mode != 'RGB':
                img_a = img_a.convert('RGB')
            if img_b.mode != 'RGB':
                img_b = img_b.convert('RGB')
            
            # 调整大小以便拼接（留出空间给文本）
            img_a = img_a.resize((256, 240), Image.Resampling.LANCZOS)
            img_b = img_b.resize((256, 240), Image.Resampling.LANCZOS)
            
            # 创建拼接图像（高度增加以容纳文本）
            dst = Image.new('RGB', (512, 280), color='white')
            dst.paste(img_a, (0, 20))
            dst.paste(img_b, (256, 20))
            
            # 绘制文本信息
            draw = ImageDraw.Draw(dst)
            
            # 提取文件名（简化路径显示）
            def get_short_path(path):
                if "#frame" in path:
                    base, frame_part = path.rsplit("#frame", 1)
                    filename = os.path.basename(base)
                    return f"{filename}#frame{frame_part}"
                return os.path.basename(path)
            
            short_path_a = get_short_path(p_a)
            short_path_b = get_short_path(p_b)
            
            # 绘制标题行
            title_text = f"Similarity: {score:.4f}"
            draw.text((10, 2), title_text, fill='black', font=font)
            
            # 绘制左侧图片信息
            left_text = f"Idx: {idx_a}"
            draw.text((10, 262), left_text, fill='blue', font=font_small)
            draw.text((10, 272), short_path_a[:40], fill='gray', font=font_small)
            
            # 绘制右侧图片信息
            right_text = f"Idx: {idx_b}"
            draw.text((266, 262), right_text, fill='blue', font=font_small)
            draw.text((266, 272), short_path_b[:40], fill='gray', font=font_small)
            
            # 保存（文件名包含索引信息）
            save_name = f"{count:04d}_idx{idx_a}_{idx_b}_sim_{score:.4f}.jpg"
            dst.save(os.path.join(img_save_dir, save_name), quality=95)
            count += 1
            
        except Exception as e:
            failed_count += 1
            if args.verbose:
                print(f"  [ERROR] Exception processing pair idx_a={idx_a}, idx_b={idx_b}: {e}")
                import traceback
                traceback.print_exc()
            continue
    
    # 保存统计信息
    stats = {
        "total_samples": len(feats),
        "epsilon": args.epsilon,
        "duplicate_pairs_found": len(duplicate_pairs),
        "images_saved": count,
        "images_failed": failed_count,
        "estimated_reduction_rate": f"{len(duplicate_pairs) / len(feats) * 100:.2f}%",
        "mean_similarity": float(np.mean(all_sims_cat)) if all_sims else 0.0,
        "median_similarity": float(np.median(all_sims_cat)) if all_sims else 0.0,
    }
    
    stats_file = os.path.join(args.output_dir, f"stats_eps_{args.epsilon:.3f}.json")
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    # 保存重复对列表（用于后续分析）
    pairs_file = os.path.join(args.output_dir, f"duplicate_pairs_eps_{args.epsilon:.3f}.json")
    with open(pairs_file, 'w') as f:
        json.dump(duplicate_pairs, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Total samples: {len(feats)}")
    print(f"Duplicate pairs found (> {args.epsilon}): {len(duplicate_pairs)}")
    print(f"Estimated reduction rate: {len(duplicate_pairs) / len(feats) * 100:.2f}%")
    print(f"Images saved: {count}")
    print(f"Images failed to load: {failed_count}")
    print(f"\nCheck the folder '{img_save_dir}' to see the actual image pairs!")
    print(f"Text file saved to: {txt_file}")
    print(f"Stats saved to: {stats_file}")
    print(f"Pairs list saved to: {pairs_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()

