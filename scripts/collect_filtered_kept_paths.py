#!/usr/bin/env python3
"""收集并过滤 kept 路径，排除 highna/slfm，输出到 dedupIndex_100t/ori"""
import argparse
import os
import re
from pathlib import Path
from typing import Set, Dict

FRAME_SUFFIX_RE = re.compile(r"#frame\d+$")
CH_SUFFIX_RE = re.compile(r"#ch\d+$")


def normalize_base_path(path_text: str) -> str:
    """移除 #frame 和 #ch 后缀，得到基础路径"""
    path_value = path_text.strip()
    path_value = CH_SUFFIX_RE.sub("", path_value)
    path_value = FRAME_SUFFIX_RE.sub("", path_value)
    return path_value


def should_exclude_path(path: str) -> bool:
    """
    应用 EXCLUDE_SQL_ORIGINAL 的过滤逻辑（Python 版本）
    排除包含以下关键词的路径（大小写不敏感）：
    - mask, flow, idr0065, labels, #GT, idr0157, highna, slfm
    """
    path_lower = path.lower()
    exclude_patterns = [
        "mask",
        "flow",
        "idr0065",
        "labels",
        "#gt",
        "idr0157",
        "highna",
        "slfm",
    ]
    return any(pattern in path_lower for pattern in exclude_patterns)


def collect_paths_from_file(file_path: str) -> Set[str]:
    """从单个文件读取路径，返回去重后的基础路径集合"""
    paths = set()
    if not os.path.exists(file_path):
        print(f"⚠️  文件不存在: {file_path}")
        return paths
    
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            base_path = normalize_base_path(line)
            if base_path:
                paths.add(base_path)
    
    return paths


def extract_channel_from_dirname(dir_name: str) -> int | None:
    """从目录名提取通道数，如 'semdedup_1ch_v1' -> 1, 'semdedup_3ch_v1' -> 3"""
    match = re.search(r"_(\d+)ch", dir_name.lower())
    if match:
        return int(match.group(1))
    return None


def collect_all_kept_paths(
    output_image_root: str,
    target_configs: list[dict],
) -> Dict[int, Set[str]]:
    """
    收集所有指定的 kept 路径，按通道数分组
    
    Args:
        output_image_root: output_image 根目录
        target_configs: 配置列表，每个配置包含 {"dir": "...", "eps": "..."}
    
    Returns:
        按通道数分组的路径字典: {channel_count: set of paths}
    """
    all_paths_by_ch: Dict[int, Set[str]] = {}
    
    for config in target_configs:
        target_dir = config["dir"]
        eps = config["eps"]
        target_path = os.path.join(output_image_root, target_dir)
        
        if not os.path.exists(target_path):
            print(f"⚠️  目录不存在: {target_path}")
            continue
        
        # 情况1: 单通道直接 kept_paths（从目录名推断通道数）
        kept_file = os.path.join(target_path, f"kept_paths_eps{eps}.txt")
        if os.path.exists(kept_file):
            print(f"📄 收集: {kept_file}")
            paths = collect_paths_from_file(kept_file)
            # 从目录名推断通道数
            ch_count = extract_channel_from_dirname(target_dir)
            if ch_count is None:
                print(f"   ⚠️  无法从目录名推断通道数，跳过: {target_dir}")
                continue
            if ch_count not in all_paths_by_ch:
                all_paths_by_ch[ch_count] = set()
            all_paths_by_ch[ch_count].update(paths)
            print(f"   找到 {len(paths)} 条路径 (归类到 {ch_count}ch)")
        
        # 情况2: 多通道 final_kept_base_ids（从 reduce/{N}ch/ 推断通道数）
        reduce_dir = os.path.join(target_path, "reduce")
        if os.path.exists(reduce_dir):
            for ch_dir in os.listdir(reduce_dir):
                ch_path = os.path.join(reduce_dir, ch_dir)
                if not os.path.isdir(ch_path):
                    continue
                # 从目录名提取通道数，如 "2ch" -> 2
                ch_match = re.match(r"(\d+)ch", ch_dir.lower())
                if not ch_match:
                    continue
                ch_count = int(ch_match.group(1))
                
                final_kept_file = os.path.join(ch_path, f"final_kept_base_ids_eps{eps}.txt")
                if os.path.exists(final_kept_file):
                    print(f"📄 收集: {final_kept_file}")
                    paths = collect_paths_from_file(final_kept_file)
                    if ch_count not in all_paths_by_ch:
                        all_paths_by_ch[ch_count] = set()
                    all_paths_by_ch[ch_count].update(paths)
                    print(f"   找到 {len(paths)} 条路径 (归类到 {ch_count}ch)")
        
        # 情况3: skipped_channels_paths（从文件名推断通道数，如 skipped_2ch_base_paths.txt）
        skipped_dir = os.path.join(target_path, "skipped_channels_paths")
        if os.path.exists(skipped_dir):
            for skipped_file in os.listdir(skipped_dir):
                if skipped_file.endswith("_base_paths.txt") and skipped_file.startswith("skipped_"):
                    skipped_path = os.path.join(skipped_dir, skipped_file)
                    # 从文件名提取通道数，如 "skipped_2ch_base_paths.txt" -> 2
                    ch_match = re.search(r"_(\d+)ch_", skipped_file.lower())
                    if not ch_match:
                        print(f"   ⚠️  无法从文件名推断通道数，跳过: {skipped_file}")
                        continue
                    ch_count = int(ch_match.group(1))
                    
                    print(f"📄 收集: {skipped_path}")
                    paths = collect_paths_from_file(skipped_path)
                    if ch_count not in all_paths_by_ch:
                        all_paths_by_ch[ch_count] = set()
                    all_paths_by_ch[ch_count].update(paths)
                    print(f"   找到 {len(paths)} 条路径 (归类到 {ch_count}ch)")
    
    return all_paths_by_ch


def parse_target_configs(config_text: str) -> list[dict]:
    """
    解析目标配置字符串
    格式: "dir1:eps1,dir2:eps2" 或 "dir1,dir2" (使用默认 eps)
    """
    configs = []
    for item in config_text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            dir_name, eps = item.split(":", 1)
            configs.append({"dir": dir_name.strip(), "eps": eps.strip()})
        else:
            # 如果没有指定 eps，需要用户单独指定
            configs.append({"dir": item, "eps": None})
    return configs


def main():
    parser = argparse.ArgumentParser(
        description="收集并过滤 kept 路径，排除 highna/slfm",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 方式1: 每个目录指定不同的 eps
  python collect_filtered_kept_paths.py \\
    --target_configs "semdedup_1ch_v1:0.015,semdedup_3ch_v1:0.01,semdedup_huge_multich_v1_tr06:0.01,semdedup_multich_regular_v1_tr06:0.01"
  
  # 方式2: 使用默认 eps（需要同时指定 --default_eps）
  python collect_filtered_kept_paths.py \\
    --target_configs "semdedup_1ch_v1,semdedup_3ch_v1" \\
    --default_eps 0.01
        """,
    )
    parser.add_argument(
        "--output_image_root",
        type=str,
        default="/mnt/huawei_deepcad/ssl-data-curation/output_image",
        help="output_image 根目录",
    )
    parser.add_argument(
        "--target_configs",
        type=str,
        required=True,
        help="逗号分隔的配置，格式: 'dir1:eps1,dir2:eps2' 或 'dir1,dir2' (需配合 --default_eps)",
    )
    parser.add_argument(
        "--default_eps",
        type=str,
        default=None,
        help="默认 eps 值（当 target_configs 中未指定 eps 时使用）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/mnt/huawei_deepcad/ssl-data-curation/dedupIndex_100t/ori",
        help="输出目录",
    )
    args = parser.parse_args()
    
    # 解析配置
    configs = parse_target_configs(args.target_configs)
    
    # 检查是否有未指定 eps 的配置
    for config in configs:
        if config["eps"] is None:
            if args.default_eps is None:
                parser.error(f"目录 {config['dir']} 未指定 eps，请使用 --default_eps 或修改 --target_configs 格式为 'dir:eps'")
            config["eps"] = args.default_eps
    
    print("=" * 60)
    print("收集并过滤 Kept 路径")
    print("=" * 60)
    print(f"输出根目录: {args.output_image_root}")
    print(f"目标配置:")
    for cfg in configs:
        print(f"  - {cfg['dir']} (eps={cfg['eps']})")
    print(f"输出目录: {args.output_dir}")
    print("-" * 60)
    
    # 收集所有路径（按通道数分组）
    print("\n📦 步骤1: 收集所有 kept 路径（按通道数分组）...")
    all_paths_by_ch = collect_all_kept_paths(args.output_image_root, configs)
    
    total_collected = sum(len(paths) for paths in all_paths_by_ch.values())
    print(f"\n✅ 总共收集到 {total_collected} 条路径，分布在 {len(all_paths_by_ch)} 个通道组:")
    for ch_count in sorted(all_paths_by_ch.keys()):
        print(f"   {ch_count}ch: {len(all_paths_by_ch[ch_count])} 条路径")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 对每个通道组分别过滤和输出
    print("\n🔍 步骤2: 应用过滤规则（排除 highna/slfm 等）...")
    import json
    
    stats_by_ch = {}
    total_filtered = 0
    total_excluded = 0
    
    for ch_count in sorted(all_paths_by_ch.keys()):
        paths = all_paths_by_ch[ch_count]
        filtered_paths = {p for p in paths if not should_exclude_path(p)}
        excluded_count = len(paths) - len(filtered_paths)
        
        # 创建通道目录
        ch_output_dir = os.path.join(args.output_dir, f"{ch_count}ch")
        os.makedirs(ch_output_dir, exist_ok=True)
        
        # 写入输出文件
        output_file = os.path.join(ch_output_dir, "filtered_kept_paths.txt")
        print(f"\n💾 {ch_count}ch: 写入 {len(filtered_paths)} 条路径...")
        print(f"   输出文件: {output_file}")
        
        with open(output_file, "w") as f:
            for path in sorted(filtered_paths):
                f.write(path + "\n")
        
        stats_by_ch[ch_count] = {
            "collected": len(paths),
            "filtered": len(filtered_paths),
            "excluded": excluded_count,
            "output_file": output_file,
        }
        
        total_filtered += len(filtered_paths)
        total_excluded += excluded_count
        
        print(f"   ✅ {ch_count}ch: 保留 {len(filtered_paths)} 条，排除 {excluded_count} 条")
    
    print(f"\n✅ 完成！总共保留 {total_filtered} 条路径，排除 {total_excluded} 条路径")
    
    # 输出统计信息
    stats_file = os.path.join(args.output_dir, "filtered_kept_stats.json")
    stats = {
        "target_configs": configs,
        "total_collected": total_collected,
        "total_filtered": total_filtered,
        "total_excluded": total_excluded,
        "by_channel": stats_by_ch,
    }
    
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"📊 统计信息已保存到: {stats_file}")


if __name__ == "__main__":
    main()

