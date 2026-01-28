"""
检查失败 shard 的诊断工具
分析 shard 中图像的实际格式（通道数、数据类型等）

自动检测失败的 shard（与 main.py 的逻辑一致）：
- 扫描输入目录中的所有 JSON shard 文件
- 检查输出目录中是否存在对应的 features_{shard_name}.npy
- 如果不存在，则认为是失败的 shard
"""
import json
import os
import cv2
import numpy as np
import glob
from collections import defaultdict
from pathlib import Path
import argparse

def inspect_image(path: str) -> dict:
    """
    检查单个图像文件的详细信息
    Returns:
        {
            "path": str,
            "exists": bool,
            "shape": tuple,
            "dtype": str,
            "channels": int,
            "is_grayscale": bool,
            "error": str or None
        }
    """
    result = {
        "path": path,
        "exists": False,
        "shape": None,
        "dtype": None,
        "channels": None,
        "is_grayscale": False,
        "error": None
    }
    
    try:
        if not os.path.exists(path):
            result["error"] = "File not found"
            return result
        
        result["exists"] = True
        
        # 使用 IMREAD_UNCHANGED 读取原始格式
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        
        if img is None:
            result["error"] = "cv2.imread returned None"
            return result
        
        result["shape"] = img.shape
        result["dtype"] = str(img.dtype)
        
        if len(img.shape) == 2:
            result["channels"] = 1
            result["is_grayscale"] = True
        elif len(img.shape) == 3:
            result["channels"] = img.shape[2]
            result["is_grayscale"] = (result["channels"] == 1)
        else:
            result["error"] = f"Unexpected shape: {img.shape}"
            
    except Exception as e:
        result["error"] = str(e)
    
    return result


def inspect_shard(shard_path: str, sample_size: int = 100) -> dict:
    """
    检查一个 shard 文件中的图像
    Args:
        shard_path: JSON shard 文件路径
        sample_size: 采样检查的图像数量（0 表示全部检查）
    Returns:
        统计信息字典
    """
    print(f"\n{'='*60}")
    print(f"检查 Shard: {shard_path}")
    print(f"{'='*60}")
    
    if not os.path.exists(shard_path):
        print(f"❌ Shard 文件不存在: {shard_path}")
        return None
    
    try:
        with open(shard_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ JSON 读取失败: {e}")
        return None
    
    # 提取文件列表
    if isinstance(data, dict):
        meta = data.get('meta', {})
        files = data.get('files', [])
        print(f"Meta: {meta}")
    elif isinstance(data, list):
        files = data
        meta = {}
    else:
        print(f"❌ 未知的 JSON 格式")
        return None
    
    print(f"总图像数: {len(files)}")
    
    # 采样检查
    if sample_size > 0 and len(files) > sample_size:
        import random
        files_to_check = random.sample(files, sample_size)
        print(f"采样检查: {sample_size} / {len(files)}")
    else:
        files_to_check = files
        print(f"检查全部: {len(files)}")
    
    # 统计信息
    stats = {
        "total_checked": 0,
        "exists_count": 0,
        "not_found_count": 0,
        "read_failed_count": 0,
        "shape_distribution": defaultdict(int),
        "dtype_distribution": defaultdict(int),
        "channels_distribution": defaultdict(int),
        "errors": []
    }
    
    # 检查每个图像
    print(f"\n开始检查图像...")
    for i, file_path in enumerate(files_to_check):
        if isinstance(file_path, dict):
            path = file_path.get('path') or file_path.get('image_path')
        else:
            path = file_path
        
        if not path:
            stats["errors"].append(f"Item {i}: No path found")
            continue
        
        stats["total_checked"] += 1
        
        if (i + 1) % 10 == 0:
            print(f"  已检查: {i+1}/{len(files_to_check)}")
        
        info = inspect_image(path)
        
        if info["error"]:
            if "not found" in info["error"].lower():
                stats["not_found_count"] += 1
            else:
                stats["read_failed_count"] += 1
                stats["errors"].append(f"{path}: {info['error']}")
        else:
            stats["exists_count"] += 1
            stats["shape_distribution"][str(info["shape"])] += 1
            stats["dtype_distribution"][info["dtype"]] += 1
            stats["channels_distribution"][info["channels"]] += 1
    
    # 打印统计结果
    print(f"\n{'='*60}")
    print(f"检查结果统计")
    print(f"{'='*60}")
    print(f"总检查数: {stats['total_checked']}")
    print(f"文件存在: {stats['exists_count']}")
    print(f"文件不存在: {stats['not_found_count']}")
    print(f"读取失败: {stats['read_failed_count']}")
    
    print(f"\n通道数分布:")
    for channels, count in sorted(stats['channels_distribution'].items()):
        print(f"  {channels} 通道: {count} 张")
    
    print(f"\n形状分布 (Top 10):")
    sorted_shapes = sorted(stats['shape_distribution'].items(), 
                          key=lambda x: x[1], reverse=True)[:10]
    for shape, count in sorted_shapes:
        print(f"  {shape}: {count} 张")
    
    print(f"\n数据类型分布:")
    for dtype, count in sorted(stats['dtype_distribution'].items()):
        print(f"  {dtype}: {count} 张")
    
    if stats['errors']:
        print(f"\n错误示例 (前 10 个):")
        for err in stats['errors'][:10]:
            print(f"  {err}")
    
    return stats


def get_output_filename(json_path: str) -> str:
    """生成输出文件名，与 main.py 和 actors.py 中的逻辑保持一致"""
    shard_name = os.path.splitext(os.path.basename(json_path))[0]
    return f"features_{shard_name}.npy"


def get_txt_filename(json_path: str) -> str:
    """生成对应的 txt 文件名（valid_paths_{shard_id}.txt）"""
    shard_name = os.path.splitext(os.path.basename(json_path))[0]
    return f"valid_paths_{shard_name}.txt"


def find_failed_shards(input_dir: str, output_dir: str, show_details: bool = True) -> list:
    """
    自动检测失败的 shard（与 main.py 的逻辑一致）
    
    Args:
        input_dir: 输入目录（包含 JSON shard 文件）
        output_dir: 输出目录（应该包含 features_*.npy 文件）
        show_details: 是否显示详细信息（包括对应的 txt 文件名）
    
    Returns:
        list of (shard_path, reason) tuples
    """
    print(f"\n{'='*60}")
    print(f"自动检测失败的 shard")
    print(f"{'='*60}")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    
    # 扫描所有 JSON 文件
    all_json_files = glob.glob(os.path.join(input_dir, "**/*.json"), recursive=True)
    print(f"\n找到 {len(all_json_files)} 个 JSON shard 文件")
    
    if not all_json_files:
        print("❌ 没有找到任何 JSON 文件！")
        return []
    
    # 检查输出目录
    if not os.path.exists(output_dir):
        print(f"⚠️ 输出目录不存在: {output_dir}")
        print("   所有 shard 都会被标记为失败")
        existing_files = set()
    else:
        existing_files = set(os.listdir(output_dir))
        print(f"输出目录中已有 {len(existing_files)} 个文件")
    
    # 找出失败的 shard
    failed_shards = []
    skipped_count = 0
    
    for json_path in all_json_files:
        target_name = get_output_filename(json_path)
        if target_name in existing_files:
            skipped_count += 1
        else:
            failed_shards.append((json_path, "missing_output"))
    
    print(f"\n已处理: {skipped_count} 个")
    print(f"失败: {len(failed_shards)} 个")
    
    # 显示失败的 shard 详细信息
    if show_details and failed_shards:
        print(f"\n{'='*60}")
        print(f"失败的 shard 详细信息:")
        print(f"{'='*60}")
        print(f"{'序号':<6} | {'Shard 名称':<50} | {'对应文件名'}")
        print("-" * 120)
        
        for i, (json_path, reason) in enumerate(failed_shards, 1):
            shard_name = os.path.splitext(os.path.basename(json_path))[0]
            npy_name = get_output_filename(json_path)
            txt_name = get_txt_filename(json_path)
            
            print(f"{i:<6} | {shard_name:<50} | npy: {npy_name}")
            print(f"{'':6} | {'':50} | txt: {txt_name}")
            print(f"{'':6} | 路径: {json_path}")
            print("-" * 120)
    
    return failed_shards


def main():
    parser = argparse.ArgumentParser(
        description="检查失败 shard 的图像格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 自动检测失败的 shard（推荐）
  python inspect_failed_shards.py \\
      --input_dir /mnt/huawei_deepcad/onepb/shards_task \\
      --output_dir /mnt/huawei_deepcad/siglip2_features/
  
  # 从 failed_shards.log 读取
  python inspect_failed_shards.py \\
      --failed_log /mnt/huawei_deepcad/siglip2_features/failed_shards.log \\
      --input_dir /mnt/huawei_deepcad/onepb/shards_task
  
  # 直接指定一个 shard
  python inspect_failed_shards.py \\
      --shard_path /mnt/huawei_deepcad/onepb/shards_task/task_000001.json
        """
    )
    parser.add_argument("--input_dir", type=str,
                       help="shard 文件所在目录",
                       default="/mnt/huawei_deepcad/onepb/shards_task")
    parser.add_argument("--output_dir", type=str,
                       help="输出目录（用于检测失败的 shard）",
                       default=None)
    parser.add_argument("--failed_log", type=str, 
                       help="failed_shards.log 文件路径（可选，如果指定则优先使用）",
                       default=None)
    parser.add_argument("--shard_path", type=str,
                       help="直接指定要检查的 shard 文件路径（可选）",
                       default=None)
    parser.add_argument("--sample_size", type=int, default=100,
                       help="每个 shard 采样检查的图像数量 (0=全部检查)")
    parser.add_argument("--list_only", action="store_true",
                       help="只列出失败的 shard 和对应文件名，不检查图像内容")
    
    args = parser.parse_args()
    
    shards_to_check = []
    
    if args.shard_path:
        # 直接指定 shard
        shards_to_check.append((args.shard_path, "manual"))
        print(f"直接指定 shard: {args.shard_path}")
    elif args.failed_log and os.path.exists(args.failed_log):
        # 从 failed_log 读取
        print(f"读取失败日志: {args.failed_log}")
        with open(args.failed_log, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                parts = line.split('\t')
                if len(parts) >= 1:
                    shard_path = parts[0]
                    reason = parts[1] if len(parts) > 1 else "unknown"
                    
                    # 如果是相对路径，拼接 input_dir
                    if not os.path.isabs(shard_path):
                        shard_path = os.path.join(args.input_dir, shard_path)
                    
                    shards_to_check.append((shard_path, reason))
        
        print(f"从日志中找到 {len(shards_to_check)} 个失败的 shard")
    elif args.output_dir:
        # 自动检测失败的 shard（推荐方式）
        failed_shards = find_failed_shards(args.input_dir, args.output_dir, show_details=True)
        shards_to_check = failed_shards
    else:
        parser.print_help()
        print("\n❌ 请指定以下选项之一：")
        print("   1. --output_dir（自动检测失败的 shard，推荐）")
        print("   2. --failed_log（从日志文件读取）")
        print("   3. --shard_path（直接指定 shard 文件）")
        return
    
    # 如果只是列出失败的 shard，不进行详细检查
    if args.list_only:
        if not shards_to_check:
            print("\n✅ 没有失败的 shard！")
        else:
            print(f"\n共 {len(shards_to_check)} 个失败的 shard")
            
            # 如果不是从 output_dir 自动检测的，也显示详细信息
            if not args.output_dir:
                print(f"\n{'='*60}")
                print(f"失败的 shard 详细信息:")
                print(f"{'='*60}")
                for i, item in enumerate(shards_to_check, 1):
                    if isinstance(item, tuple):
                        shard_path, reason = item
                    else:
                        shard_path = item
                        reason = "unknown"
                    
                    shard_name = os.path.splitext(os.path.basename(shard_path))[0]
                    npy_name = get_output_filename(shard_path)
                    txt_name = get_txt_filename(shard_path)
                    
                    print(f"{i}. {shard_name}")
                    print(f"   npy: {npy_name}")
                    print(f"   txt: {txt_name}")
                    print(f"   路径: {shard_path}")
                    print(f"   原因: {reason}")
                    print()
        return
    
    # 检查每个 shard
    all_stats = []
    for item in shards_to_check:
        if isinstance(item, tuple):
            shard_path, reason = item
            print(f"\n\n失败原因: {reason}")
        else:
            shard_path = item
            reason = "manual"
        
        stats = inspect_shard(shard_path, sample_size=args.sample_size)
        if stats:
            all_stats.append((shard_path, reason, stats))
    
    # 汇总统计
    if len(all_stats) > 1:
        print(f"\n\n{'='*60}")
        print(f"汇总统计 ({len(all_stats)} 个 shard)")
        print(f"{'='*60}")
        
        total_channels = defaultdict(int)
        for _, _, stats in all_stats:
            for channels, count in stats['channels_distribution'].items():
                total_channels[channels] += count
        
        print(f"\n所有 shard 的通道数汇总:")
        for channels, count in sorted(total_channels.items()):
            print(f"  {channels} 通道: {count} 张")


if __name__ == "__main__":
    main()

