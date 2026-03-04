#!/usr/bin/env python3
"""
HighNA 多通道去重编排脚本（Map-Reduce 交叉验证）

目标：
1) Split: 按 `#ch{idx}` 将 merged 特征拆分为各通道子集
2) Map:   对每个通道独立调用 run_semdedup_simple.py
3) Reduce:对各通道 removed 列表做 base_id 交集，得到最终删除名单

说明：
- 本脚本不修改底层 SemDeDup 算法，仅做外围编排。
- 建议每次只处理同一“总通道数”的数据池（例如仅 3ch 池）。
"""

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Set, Tuple

import numpy as np


CH_SUFFIX_RE = re.compile(r"#ch(\d+)$")


def parse_args():
    parser = argparse.ArgumentParser(
        description="HighNA multichannel dedup orchestration (split/map/reduce)"
    )
    parser.add_argument("--data_path", type=str, required=True, help="Merged feature npy path")
    parser.add_argument("--paths_file", type=str, required=True, help="Merged paths txt path")
    parser.add_argument("--output_dir", type=str, required=True, help="Output root dir")

    parser.add_argument(
        "--channel_count",
        type=int,
        required=True,
        help="Expected channel count of current pool (e.g., 2/3/5)",
    )
    parser.add_argument(
        "--channels",
        type=str,
        default=None,
        help="Optional channel ids, e.g. '0,1,2'. Default: 0..channel_count-1",
    )
    parser.add_argument(
        "--eps_list",
        type=str,
        required=True,
        help="Comma-separated eps list, must match SemDeDup run, e.g. '0.05,0.1'",
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "split", "map", "reduce"],
        help="Run mode",
    )
    parser.add_argument(
        "--strict_missing_channel",
        action="store_true",
        help="If enabled, missing removed_paths in any channel raises error in reduce stage",
    )

    parser.add_argument(
        "--semdedup_script",
        type=str,
        default=None,
        help="Path to run_semdedup_simple.py (default: scripts/semdedup/run_semdedup_simple.py)",
    )
    parser.add_argument(
        "--python_bin",
        type=str,
        default=sys.executable,
        help="Python executable for subprocess run",
    )
    parser.add_argument(
        "--semdedup_args",
        type=str,
        default="",
        help=(
            "Extra args forwarded to run_semdedup_simple.py, "
            "e.g. \"--n_clusters 50000 --train_ratio 0.05 --num_gpus 4 --dedup_version v2\""
        ),
    )
    return parser.parse_args()


def parse_channels(channel_count: int, channels_text: str) -> List[int]:
    if channels_text is None:
        return list(range(channel_count))
    channels = []
    for token in channels_text.split(","):
        token = token.strip()
        if not token:
            continue
        channels.append(int(token))
    if not channels:
        raise ValueError("channels is empty")
    return sorted(set(channels))


def parse_eps_list(eps_text: str) -> List[float]:
    eps_values = []
    for token in eps_text.split(","):
        token = token.strip()
        if not token:
            continue
        eps_values.append(float(token))
    if not eps_values:
        raise ValueError("eps_list is empty")
    return eps_values


def normalize_base_id(path: str) -> str:
    """去除末尾通道后缀: xxx#ch1 -> xxx"""
    return CH_SUFFIX_RE.sub("", path)


def extract_channel(path: str) -> int:
    match = CH_SUFFIX_RE.search(path)
    return int(match.group(1)) if match else -1


def load_paths(paths_file: str) -> List[str]:
    with open(paths_file, "r") as f:
        return [line.rstrip("\n") for line in f]


def split_by_channel(
    data_path: str,
    paths_file: str,
    output_dir: str,
    channels: List[int],
) -> Tuple[Dict[int, str], Dict[int, str], Set[str], Dict[str, int]]:
    """
    按通道拆分 merged features + paths。
    返回:
      - channel_feature_path
      - channel_paths_path
      - all_base_ids
      - split_stats
    """
    os.makedirs(output_dir, exist_ok=True)
    split_dir = os.path.join(output_dir, "split")
    os.makedirs(split_dir, exist_ok=True)

    data = np.load(data_path, mmap_mode="r")
    n_samples, feat_dim = data.shape
    paths = load_paths(paths_file)

    if len(paths) != n_samples:
        raise ValueError(
            f"paths count != feature rows: {len(paths)} vs {n_samples}. "
            "Please make sure merged files are aligned."
        )

    channel_to_indices: Dict[int, List[int]] = {ch: [] for ch in channels}
    all_base_ids: Set[str] = set()
    bad_suffix = 0
    unknown_channel = 0

    for idx, p in enumerate(paths):
        ch = extract_channel(p)
        if ch < 0:
            bad_suffix += 1
            continue
        if ch not in channel_to_indices:
            unknown_channel += 1
            continue
        channel_to_indices[ch].append(idx)
        all_base_ids.add(normalize_base_id(p))

    channel_feature_path: Dict[int, str] = {}
    channel_paths_path: Dict[int, str] = {}

    for ch in channels:
        out_ch_dir = os.path.join(split_dir, f"ch{ch}")
        os.makedirs(out_ch_dir, exist_ok=True)

        indices = np.array(channel_to_indices[ch], dtype=np.int64)
        n_ch = len(indices)

        feat_out = os.path.join(out_ch_dir, f"features_ch{ch}.npy")
        path_out = os.path.join(out_ch_dir, f"paths_ch{ch}.txt")

        # 采用 memmap + chunk 方式，避免一次性大内存索引
        out_mem = np.lib.format.open_memmap(
            feat_out, mode="w+", dtype=data.dtype, shape=(n_ch, feat_dim)
        )
        chunk = 65536
        for start in range(0, n_ch, chunk):
            end = min(start + chunk, n_ch)
            out_mem[start:end] = data[indices[start:end]]
        del out_mem

        with open(path_out, "w") as f:
            for i in indices:
                f.write(paths[int(i)] + "\n")

        channel_feature_path[ch] = feat_out
        channel_paths_path[ch] = path_out

    split_stats = {
        "total_samples": int(n_samples),
        "feature_dim": int(feat_dim),
        "bad_suffix_rows": int(bad_suffix),
        "unknown_channel_rows": int(unknown_channel),
    }
    for ch in channels:
        split_stats[f"channel_{ch}_rows"] = int(len(channel_to_indices[ch]))

    with open(os.path.join(output_dir, "split_stats.json"), "w") as f:
        json.dump(split_stats, f, indent=2)

    return channel_feature_path, channel_paths_path, all_base_ids, split_stats


def run_map_stage(
    semdedup_script: str,
    python_bin: str,
    channel_feature_path: Dict[int, str],
    channel_paths_path: Dict[int, str],
    output_dir: str,
    eps_list: str,
    semdedup_args: str,
):
    map_root = os.path.join(output_dir, "map")
    os.makedirs(map_root, exist_ok=True)
    cmds_for_reproduce = []

    for ch in sorted(channel_feature_path.keys()):
        out_ch = os.path.join(map_root, f"out_ch{ch}")
        os.makedirs(out_ch, exist_ok=True)

        cmd = [
            python_bin,
            semdedup_script,
            "--data_path",
            channel_feature_path[ch],
            "--paths_file",
            channel_paths_path[ch],
            "--output_dir",
            out_ch,
            "--eps_list",
            eps_list,
        ]
        extra = semdedup_args.strip().split()
        if extra:
            cmd.extend(extra)

        print("[MAP] Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        cmds_for_reproduce.append(" ".join(cmd))

    with open(os.path.join(output_dir, "map_commands.sh"), "w") as f:
        for line in cmds_for_reproduce:
            f.write(line + "\n")


def read_removed_base_ids(removed_file: str) -> Set[str]:
    base_ids: Set[str] = set()
    with open(removed_file, "r") as f:
        for line in f:
            p = line.strip()
            if not p:
                continue
            base_ids.add(normalize_base_id(p))
    return base_ids


def run_reduce_stage(
    output_dir: str,
    channels: List[int],
    eps_values: List[float],
    all_base_ids: Set[str],
    strict_missing_channel: bool,
):
    map_root = os.path.join(output_dir, "map")
    reduce_root = os.path.join(output_dir, "reduce")
    os.makedirs(reduce_root, exist_ok=True)

    for eps in eps_values:
        channel_removed_sets: List[Set[str]] = []
        per_channel_counts: Dict[str, int] = {}
        missing_channels: List[int] = []

        for ch in channels:
            removed_file = os.path.join(map_root, f"out_ch{ch}", f"removed_paths_eps{eps}.txt")
            if not os.path.exists(removed_file):
                missing_channels.append(ch)
                continue
            removed_set = read_removed_base_ids(removed_file)
            channel_removed_sets.append(removed_set)
            per_channel_counts[f"ch{ch}"] = int(len(removed_set))

        if missing_channels and strict_missing_channel:
            raise FileNotFoundError(
                f"Missing removed_paths for eps={eps}, channels={missing_channels}"
            )

        # 全票否决：所有通道都判删才最终删
        if channel_removed_sets:
            final_removed = set.intersection(*channel_removed_sets)
        else:
            final_removed = set()

        final_kept = all_base_ids - final_removed

        removed_out = os.path.join(reduce_root, f"final_removed_base_ids_eps{eps}.txt")
        kept_out = os.path.join(reduce_root, f"final_kept_base_ids_eps{eps}.txt")
        stats_out = os.path.join(reduce_root, f"final_stats_eps{eps}.json")

        with open(removed_out, "w") as f:
            for p in sorted(final_removed):
                f.write(p + "\n")
        with open(kept_out, "w") as f:
            for p in sorted(final_kept):
                f.write(p + "\n")

        stats = {
            "eps": eps,
            "channels_expected": channels,
            "channels_found": sorted(
                int(key[2:]) for key in per_channel_counts.keys() if key.startswith("ch")
            ),
            "missing_channels": missing_channels,
            "all_base_ids": int(len(all_base_ids)),
            "final_removed_base_ids": int(len(final_removed)),
            "final_kept_base_ids": int(len(final_kept)),
            "per_channel_removed_counts": per_channel_counts,
        }
        with open(stats_out, "w") as f:
            json.dump(stats, f, indent=2)

        print(
            f"[REDUCE] eps={eps} | removed={len(final_removed)} | kept={len(final_kept)} | "
            f"missing_channels={missing_channels}"
        )


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    channels = parse_channels(args.channel_count, args.channels)
    eps_values = parse_eps_list(args.eps_list)

    default_semdedup = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "run_semdedup_simple.py"
    )
    semdedup_script = args.semdedup_script or default_semdedup
    if args.mode in ("all", "map") and not os.path.exists(semdedup_script):
        raise FileNotFoundError(f"semdedup_script not found: {semdedup_script}")

    # Split (for all/split)
    if args.mode in ("all", "split"):
        print("[STAGE] split")
        split_by_channel(
            data_path=args.data_path,
            paths_file=args.paths_file,
            output_dir=args.output_dir,
            channels=channels,
        )
        if args.mode == "split":
            print("Done: split stage.")
            return

    # Map 需要 split 产物，all/map 都从 split 目录读取
    channel_feature_path = {}
    channel_paths_path = {}
    for ch in channels:
        feat_path = os.path.join(args.output_dir, "split", f"ch{ch}", f"features_ch{ch}.npy")
        path_path = os.path.join(args.output_dir, "split", f"ch{ch}", f"paths_ch{ch}.txt")
        if not os.path.exists(feat_path) or not os.path.exists(path_path):
            raise FileNotFoundError(
                f"Missing split files for ch{ch}. Please run split stage first."
            )
        channel_feature_path[ch] = feat_path
        channel_paths_path[ch] = path_path

    # Map
    if args.mode in ("all", "map"):
        print("[STAGE] map")
        run_map_stage(
            semdedup_script=semdedup_script,
            python_bin=args.python_bin,
            channel_feature_path=channel_feature_path,
            channel_paths_path=channel_paths_path,
            output_dir=args.output_dir,
            eps_list=args.eps_list,
            semdedup_args=args.semdedup_args,
        )
        if args.mode == "map":
            print("Done: map stage.")
            return

    # Reduce 需要 all_base_ids，可由原始 paths_file恢复
    print("[STAGE] reduce")
    all_base_ids = set()
    for p in load_paths(args.paths_file):
        if extract_channel(p) >= 0:
            all_base_ids.add(normalize_base_id(p))

    run_reduce_stage(
        output_dir=args.output_dir,
        channels=channels,
        eps_values=eps_values,
        all_base_ids=all_base_ids,
        strict_missing_channel=args.strict_missing_channel,
    )
    print("Done: all stages finished.")


if __name__ == "__main__":
    main()


