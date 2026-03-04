#!/usr/bin/env python3
"""普通多通道数据 SemDeDup 编排（基于 features/valid_paths 分片文件）。"""
import argparse
import glob
import json
import os
import re
import shlex
import subprocess
from collections import defaultdict

import numpy as np


NAME_RE = re.compile(r"task_(?:huge_)?(\d+)CH_target(\d+)_")


def parse_args():
    parser = argparse.ArgumentParser(description="SemDeDup for multi-channel shard features")
    parser.add_argument("--source_dir", type=str, required=True, help="目录中包含 features_*.npy + valid_paths_*.txt")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--eps_list", type=str, required=True, help="如 0.01,0.05")
    parser.add_argument("--mode", choices=["all", "split", "map", "reduce"], default="all")
    parser.add_argument(
        "--semdedup_script",
        type=str,
        default="/mnt/huawei_deepcad/ssl-data-curation/scripts/semdedup/run_semdedup_simple.py",
    )
    parser.add_argument("--python_bin", type=str, default="python")
    parser.add_argument("--semdedup_args", type=str, default="")
    parser.add_argument(
        "--semdedup_args_by_total_ch_file",
        type=str,
        default=None,
        help='JSON 文件，示例: {"2":"--n_clusters 800 --train_ratio 0.15","4":"--n_clusters 2000"}',
    )
    parser.add_argument(
        "--only_total_ch",
        type=str,
        default=None,
        help="仅处理指定总通道数，逗号分隔，如 2,4,5",
    )
    return parser.parse_args()


def parse_eps_list(eps_text: str) -> list[float]:
    return [float(x.strip()) for x in eps_text.split(",") if x.strip()]


def parse_only_total_ch(text: str | None) -> set[str]:
    if not text:
        return set()
    return {x.strip() for x in text.split(",") if x.strip()}


def load_total_ch_args_map(file_path: str | None) -> dict[str, str]:
    if not file_path:
        return {}
    with open(file_path, "r") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("semdedup_args_by_total_ch_file 必须是 JSON 对象")
    mapping: dict[str, str] = {}
    for key, value in data.items():
        mapping[str(key)] = str(value).strip()
    return mapping


def base_id(path_with_channel: str) -> str:
    return path_with_channel.rsplit("#ch", 1)[0]


def collect_feature_pairs(source_dir: str) -> dict[int, dict[int, list[tuple[str, str]]]]:
    grouped = defaultdict(lambda: defaultdict(list))
    feat_files = sorted(glob.glob(os.path.join(source_dir, "**/features_*.npy"), recursive=True))
    for feat_path in feat_files:
        txt_path = os.path.join(
            os.path.dirname(feat_path),
            os.path.basename(feat_path).replace("features_", "valid_paths_").replace(".npy", ".txt"),
        )
        if not os.path.exists(txt_path):
            continue
        m = NAME_RE.search(os.path.basename(feat_path))
        if not m:
            continue
        total_ch = int(m.group(1))
        target_ch = int(m.group(2))
        grouped[total_ch][target_ch].append((feat_path, txt_path))
    return grouped


def merge_group(group_items: list[tuple[str, str]], out_feat: str, out_txt: str):
    total_rows = 0
    feat_dim = 0
    dtype = None
    for feat_path, _ in group_items:
        arr = np.load(feat_path, mmap_mode="r")
        total_rows += arr.shape[0]
        if feat_dim == 0:
            feat_dim = arr.shape[1]
            dtype = arr.dtype
    merged = np.lib.format.open_memmap(out_feat, mode="w+", dtype=dtype, shape=(total_rows, feat_dim))
    cursor = 0
    with open(out_txt, "w") as fout:
        for feat_path, txt_path in group_items:
            arr = np.load(feat_path, mmap_mode="r")
            rows = arr.shape[0]
            merged[cursor : cursor + rows] = arr
            cursor += rows
            with open(txt_path, "r") as fin:
                fout.write(fin.read())
    del merged


def run_split(grouped, output_dir):
    split_root = os.path.join(output_dir, "split")
    os.makedirs(split_root, exist_ok=True)
    manifest = {}
    for total_ch, by_target in grouped.items():
        manifest[str(total_ch)] = {}
        for target_ch, items in by_target.items():
            out_dir = os.path.join(split_root, f"{total_ch}ch", f"target_ch{target_ch}")
            os.makedirs(out_dir, exist_ok=True)
            out_feat = os.path.join(out_dir, f"features_{total_ch}ch_target{target_ch}.npy")
            out_txt = os.path.join(out_dir, f"paths_{total_ch}ch_target{target_ch}.txt")
            merge_group(items, out_feat, out_txt)
            manifest[str(total_ch)][str(target_ch)] = {"feat": out_feat, "txt": out_txt}
    with open(os.path.join(output_dir, "split_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def filter_manifest(manifest: dict, only_total_ch: set[str]) -> dict:
    if not only_total_ch:
        return manifest
    filtered = {k: v for k, v in manifest.items() if str(k) in only_total_ch}
    if not filtered:
        raise ValueError(f"only_total_ch={sorted(only_total_ch)} 没有匹配到任何分组")
    return filtered


def run_map(manifest, args, total_ch_args_map):
    map_root = os.path.join(args.output_dir, "map")
    os.makedirs(map_root, exist_ok=True)
    global_extra = shlex.split(args.semdedup_args.strip()) if args.semdedup_args.strip() else []
    for total_ch, by_target in manifest.items():
        local_arg_text = total_ch_args_map.get(str(total_ch), total_ch_args_map.get("default", ""))
        local_extra = shlex.split(local_arg_text) if local_arg_text else []
        extra = local_extra if local_extra else global_extra
        for target_ch, files in by_target.items():
            out_dir = os.path.join(map_root, f"{total_ch}ch", f"target_ch{target_ch}")
            os.makedirs(out_dir, exist_ok=True)
            cmd = [
                args.python_bin,
                args.semdedup_script,
                "--data_path",
                files["feat"],
                "--paths_file",
                files["txt"],
                "--output_dir",
                out_dir,
                "--eps_list",
                args.eps_list,
            ] + extra
            print(f"[MAP][{total_ch}ch][target{target_ch}]", " ".join(cmd))
            subprocess.run(cmd, check=True)


def run_reduce(manifest, output_dir, eps_values):
    reduce_root = os.path.join(output_dir, "reduce")
    map_root = os.path.join(output_dir, "map")
    os.makedirs(reduce_root, exist_ok=True)
    for total_ch, by_target in manifest.items():
        targets = sorted(int(x) for x in by_target.keys())
        target_dir = os.path.join(reduce_root, f"{total_ch}ch")
        os.makedirs(target_dir, exist_ok=True)
        all_base_ids = set()
        for target_ch in targets:
            split_txt = by_target[str(target_ch)]["txt"]
            with open(split_txt, "r") as f:
                for line in f:
                    path_text = line.strip()
                    if path_text:
                        all_base_ids.add(base_id(path_text))
        for eps in eps_values:
            removed_sets = []
            for target_ch in targets:
                rm_file = os.path.join(
                    map_root, f"{total_ch}ch", f"target_ch{target_ch}", f"removed_paths_eps{eps}.txt"
                )
                if not os.path.exists(rm_file):
                    continue
                with open(rm_file, "r") as f:
                    removed_sets.append({base_id(x.strip()) for x in f if x.strip()})
            final_removed = set.intersection(*removed_sets) if removed_sets else set()
            final_kept = all_base_ids - final_removed
            removed_file = os.path.join(target_dir, f"final_removed_base_ids_eps{eps}.txt")
            with open(removed_file, "w") as f:
                for p in sorted(final_removed):
                    f.write(p + "\n")
            kept_file = os.path.join(target_dir, f"final_kept_base_ids_eps{eps}.txt")
            with open(kept_file, "w") as f:
                for p in sorted(final_kept):
                    f.write(p + "\n")
            stats = {
                "total_channels": int(total_ch),
                "targets": targets,
                "eps": eps,
                "final_removed_count": len(final_removed),
                "final_kept_count": len(final_kept),
                "all_base_ids_count": len(all_base_ids),
            }
            with open(os.path.join(target_dir, f"final_stats_eps{eps}.json"), "w") as f:
                json.dump(stats, f, indent=2)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    manifest_file = os.path.join(args.output_dir, "split_manifest.json")
    if args.mode in ("all", "split"):
        grouped = collect_feature_pairs(args.source_dir)
        run_split(grouped, args.output_dir)
        if args.mode == "split":
            return
    if not os.path.exists(manifest_file):
        raise FileNotFoundError("split_manifest.json 不存在，请先跑 --mode split 或 --mode all")
    with open(manifest_file, "r") as f:
        manifest = json.load(f)
    manifest = filter_manifest(manifest, parse_only_total_ch(args.only_total_ch))
    total_ch_args_map = load_total_ch_args_map(args.semdedup_args_by_total_ch_file)
    if args.mode in ("all", "map"):
        run_map(manifest, args, total_ch_args_map)
        if args.mode == "map":
            return
    run_reduce(manifest, args.output_dir, parse_eps_list(args.eps_list))


if __name__ == "__main__":
    main()


