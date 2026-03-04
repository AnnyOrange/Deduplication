#!/usr/bin/env python3
"""
HighNA 特征合并脚本（按通道池分流）

功能：
1) 合并全部 shard 特征 -> highna_all_features.npy + highna_all_paths.txt
2) 单通道池：
   - no_ch: ...#frameK
3) 多通道池（按同一 base_id 的总通道数分组）：
   - with_ch2: base_id 拥有 2 个通道
   - with_ch3: base_id 拥有 3 个通道
   - with_ch4 / with_ch5 ... 依数据自动生成
4) 输出统计信息，便于后续 SemDeDup 参数设置
"""

import argparse
import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm


CH_SUFFIX_RE = re.compile(r"#ch\d+$")


@dataclass
class ShardMeta:
    feature_path: str
    path_txt: str
    rows: int
    dim: int
    with_ch_rows: int
    no_ch_rows: int


def parse_args():
    parser = argparse.ArgumentParser(description="Merge HighNA feature shards")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="/mnt/huawei_deepcad/siglip2_features_highNA_file",
        help="Directory containing features_task_*.npy and valid_paths_task_*.txt",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/mnt/huawei_deepcad/largedata_npy/HIGHNA_MERGED",
        help="Output directory",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Strict mode: fail when row count does not match txt line count",
    )
    return parser.parse_args()


def _infer_txt_path(feature_path: str) -> str:
    base = os.path.basename(feature_path)
    if not base.startswith("features_") or not base.endswith(".npy"):
        raise ValueError(f"Unexpected feature filename: {feature_path}")
    txt_base = base.replace("features_", "valid_paths_").replace(".npy", ".txt")
    return os.path.join(os.path.dirname(feature_path), txt_base)


def _count_paths(path_txt: str):
    total = 0
    with_ch = 0
    with open(path_txt, "r") as f:
        for line in f:
            p = line.rstrip("\n")
            if not p:
                continue
            total += 1
            if CH_SUFFIX_RE.search(p):
                with_ch += 1
    return total, with_ch, total - with_ch


def _save_empty_npy(path: str, dim: int, dtype):
    arr = np.empty((0, dim), dtype=dtype)
    np.save(path, arr)


def _extract_base_id(path: str) -> Tuple[str, bool]:
    """
    返回:
      - base_id: 去掉 #chN 后的 id
      - has_ch: 是否带通道后缀
    """
    m = CH_SUFFIX_RE.search(path)
    if not m:
        return path, False
    return path[: m.start()], True


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    feature_files = sorted(
        glob.glob(os.path.join(args.input_dir, "**/features_task_*.npy"), recursive=True)
    )
    if not feature_files:
        raise FileNotFoundError(f"No feature shard found in {args.input_dir}")

    print(f"[1/4] Scanning shards from: {args.input_dir}")
    shard_metas: List[ShardMeta] = []
    total_rows = 0
    total_with_ch = 0
    total_no_ch = 0
    feat_dim = None
    feat_dtype = None
    bad_shards = []
    # base_id -> observed channel suffix set, e.g. {"...#frame10": {"#ch0","#ch1","#ch2"}}
    base_to_channels: Dict[str, set] = {}

    for feat_path in tqdm(feature_files, desc="scan"):
        txt_path = _infer_txt_path(feat_path)
        if not os.path.exists(txt_path):
            bad_shards.append((feat_path, "missing_txt"))
            continue

        feat = np.load(feat_path, mmap_mode="r")
        if feat.ndim != 2:
            bad_shards.append((feat_path, f"feature_ndim={feat.ndim}"))
            continue

        rows, dim = feat.shape
        if feat_dim is None:
            feat_dim = int(dim)
            feat_dtype = feat.dtype
        elif int(dim) != feat_dim:
            bad_shards.append((feat_path, f"dim_mismatch={dim},expect={feat_dim}"))
            continue

        txt_total, txt_with_ch, txt_no_ch = _count_paths(txt_path)
        if txt_total != rows:
            reason = f"row_mismatch: npy={rows}, txt={txt_total}"
            if args.strict:
                raise ValueError(f"{feat_path} -> {reason}")
            bad_shards.append((feat_path, reason))
            continue

        # 记录每个 base_id 的通道集合（用于后续 with_ch2/3/... 分池）
        with open(txt_path, "r") as f:
            for line in f:
                p = line.rstrip("\n")
                if not p:
                    continue
                base_id, has_ch = _extract_base_id(p)
                if not has_ch:
                    continue
                ch_suffix = p[len(base_id) :]  # 例如 "#ch2"
                if base_id not in base_to_channels:
                    base_to_channels[base_id] = set()
                base_to_channels[base_id].add(ch_suffix)

        shard_metas.append(
            ShardMeta(
                feature_path=feat_path,
                path_txt=txt_path,
                rows=int(rows),
                dim=int(dim),
                with_ch_rows=int(txt_with_ch),
                no_ch_rows=int(txt_no_ch),
            )
        )
        total_rows += int(rows)
        total_with_ch += int(txt_with_ch)
        total_no_ch += int(txt_no_ch)

    if not shard_metas:
        raise RuntimeError("No valid shard to merge.")

    print(f"  valid shards      : {len(shard_metas)}")
    print(f"  skipped bad shards: {len(bad_shards)}")
    print(f"  total rows        : {total_rows}")
    print(f"  with_ch rows      : {total_with_ch}")
    print(f"  no_ch rows        : {total_no_ch}")
    print(f"  feature dim       : {feat_dim}")
    print(f"  feature dtype     : {feat_dtype}")

    # base_id -> channel_count 分桶（仅对 has_ch 样本）
    base_to_group_size: Dict[str, int] = {
        b: len(ch_set) for b, ch_set in base_to_channels.items()
    }
    group_sizes = sorted(set(base_to_group_size.values()))

    # 统计每个通道池的行数（row-level）
    group_rows: Dict[int, int] = {g: 0 for g in group_sizes}
    print("[2/4] Counting rows per multi-channel group...")
    for meta in tqdm(shard_metas, desc="count_groups"):
        with open(meta.path_txt, "r") as f:
            for line in f:
                p = line.rstrip("\n")
                if not p:
                    continue
                base_id, has_ch = _extract_base_id(p)
                if not has_ch:
                    continue
                group = base_to_group_size.get(base_id)
                if group is not None:
                    group_rows[group] += 1

    # output names
    out_all_feat = os.path.join(args.output_dir, "highna_all_features.npy")
    out_all_path = os.path.join(args.output_dir, "highna_all_paths.txt")
    out_no_feat = os.path.join(args.output_dir, "highna_no_ch_features.npy")
    out_no_path = os.path.join(args.output_dir, "highna_no_ch_paths.txt")
    out_stats = os.path.join(args.output_dir, "highna_merge_stats.json")

    # 多通道分组输出文件路径
    out_group_feat: Dict[int, str] = {}
    out_group_path: Dict[int, str] = {}
    for g in group_sizes:
        out_group_feat[g] = os.path.join(args.output_dir, f"highna_with_ch{g}_features.npy")
        out_group_path[g] = os.path.join(args.output_dir, f"highna_with_ch{g}_paths.txt")

    print("[3/4] Allocating output arrays...")
    all_mm = np.lib.format.open_memmap(
        out_all_feat, mode="w+", dtype=feat_dtype, shape=(total_rows, feat_dim)
    )
    no_mm = None
    group_mm: Dict[int, np.memmap] = {}

    # 兼容性保留：仍然输出总体 with_ch（供快速检查，不建议直接去重使用）
    out_with_feat = os.path.join(args.output_dir, "highna_with_ch_features.npy")
    out_with_path = os.path.join(args.output_dir, "highna_with_ch_paths.txt")
    if total_with_ch > 0:
        with_mm = np.lib.format.open_memmap(
            out_with_feat, mode="w+", dtype=feat_dtype, shape=(total_with_ch, feat_dim)
        )
    else:
        with_mm = None
        _save_empty_npy(out_with_feat, feat_dim, feat_dtype)

    for g in group_sizes:
        rows_g = group_rows[g]
        if rows_g > 0:
            group_mm[g] = np.lib.format.open_memmap(
                out_group_feat[g], mode="w+", dtype=feat_dtype, shape=(rows_g, feat_dim)
            )
        else:
            _save_empty_npy(out_group_feat[g], feat_dim, feat_dtype)

    if total_no_ch > 0:
        no_mm = np.lib.format.open_memmap(
            out_no_feat, mode="w+", dtype=feat_dtype, shape=(total_no_ch, feat_dim)
        )
    else:
        _save_empty_npy(out_no_feat, feat_dim, feat_dtype)

    print("[4/4] Merging shards...")
    all_idx = 0
    with_idx = 0
    no_idx = 0
    group_idx: Dict[int, int] = {g: 0 for g in group_sizes}

    group_path_handles = {g: open(out_group_path[g], "w") for g in group_sizes}
    try:
        with open(out_all_path, "w") as f_all, open(out_with_path, "w") as f_with, open(
            out_no_path, "w"
        ) as f_no:
            for meta in tqdm(shard_metas, desc="merge"):
                feat = np.load(meta.feature_path, mmap_mode="r")
                n = meta.rows

                # write all features block
                all_mm[all_idx : all_idx + n] = feat

                # read txt once
                with open(meta.path_txt, "r") as f:
                    paths = [line.rstrip("\n") for line in f if line.rstrip("\n")]

                # write all paths
                for p in paths:
                    f_all.write(p + "\n")

                # split masks
                mask_with = np.fromiter(
                    (bool(CH_SUFFIX_RE.search(p)) for p in paths), dtype=bool, count=n
                )
                idx_with = np.where(mask_with)[0]
                idx_no = np.where(~mask_with)[0]

                if with_mm is not None and len(idx_with) > 0:
                    with_mm[with_idx : with_idx + len(idx_with)] = feat[idx_with]
                    for i in idx_with:
                        f_with.write(paths[int(i)] + "\n")
                    with_idx += len(idx_with)

                if no_mm is not None and len(idx_no) > 0:
                    no_mm[no_idx : no_idx + len(idx_no)] = feat[idx_no]
                    for i in idx_no:
                        f_no.write(paths[int(i)] + "\n")
                    no_idx += len(idx_no)

                # 按 with_ch 的总通道数分桶（with_ch2/3/4/...）
                for i in idx_with:
                    p = paths[int(i)]
                    base_id, _ = _extract_base_id(p)
                    g = base_to_group_size.get(base_id)
                    if g is None:
                        continue
                    mm = group_mm.get(g)
                    if mm is not None:
                        cur = group_idx[g]
                        mm[cur : cur + 1] = feat[int(i) : int(i) + 1]
                        group_path_handles[g].write(p + "\n")
                        group_idx[g] = cur + 1

                all_idx += n
    finally:
        for h in group_path_handles.values():
            h.close()

    del all_mm
    if with_mm is not None:
        del with_mm
    if no_mm is not None:
        del no_mm
    for mm in group_mm.values():
        del mm

    stats = {
        "input_dir": args.input_dir,
        "output_dir": args.output_dir,
        "total_feature_files_scanned": len(feature_files),
        "valid_shards": len(shard_metas),
        "bad_shards": len(bad_shards),
        "feature_dim": int(feat_dim),
        "dtype": str(feat_dtype),
        "total_rows_all": int(total_rows),
        "total_rows_with_ch": int(total_with_ch),
        "total_rows_no_ch": int(total_no_ch),
        "multi_channel_group_rows": {f"with_ch{k}": int(v) for k, v in group_rows.items()},
        "strict_mode": bool(args.strict),
        "bad_shard_examples": bad_shards[:20],
    }
    with open(out_stats, "w") as f:
        json.dump(stats, f, indent=2)

    print("Done!")
    print(f"  all   : {out_all_feat} + {out_all_path}")
    print(f"  with  : {out_with_feat} + {out_with_path}  (mixed, for quick check only)")
    print(f"  no_ch : {out_no_feat} + {out_no_path}")
    for g in group_sizes:
        print(f"  with_ch{g}: {out_group_feat[g]} + {out_group_path[g]}")
    print(f"  stats : {out_stats}")


if __name__ == "__main__":
    main()


