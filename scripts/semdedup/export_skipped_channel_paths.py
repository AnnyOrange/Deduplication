#!/usr/bin/env python3
"""导出未纳入去重的通道组路径清单。"""
import argparse
import json
import os
import re
from typing import Dict, List, Set


CH_SUFFIX_RE = re.compile(r"#ch\d+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export skipped-channel paths from semdedup outputs")
    parser.add_argument("--run_dir", type=str, required=True, help="去重运行目录（包含 split_manifest.json）")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="导出目录，默认 <run_dir>/skipped_channels_paths",
    )
    return parser.parse_args()


def load_manifest(manifest_path: str) -> Dict[str, Dict[str, Dict[str, str]]]:
    with open(manifest_path, "r") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("split_manifest.json 格式无效")
    return data


def get_deduped_total_ch(run_dir: str) -> Set[str]:
    reduce_dir = os.path.join(run_dir, "reduce")
    if not os.path.isdir(reduce_dir):
        return set()
    deduped: Set[str] = set()
    for name in os.listdir(reduce_dir):
        if name.endswith("ch"):
            deduped.add(name[:-2])
    return deduped


def normalize_base_path(path_text: str) -> str:
    return CH_SUFFIX_RE.sub("", path_text.strip())


def collect_paths_from_group(group_info: Dict[str, Dict[str, str]]) -> tuple[Set[str], Set[str]]:
    base_paths: Set[str] = set()
    raw_paths: Set[str] = set()
    for _, info in group_info.items():
        txt_path = info.get("txt")
        if not txt_path or not os.path.exists(txt_path):
            continue
        with open(txt_path, "r") as handle:
            for line in handle:
                p = line.strip()
                if not p:
                    continue
                raw_paths.add(p)
                base_paths.add(normalize_base_path(p))
    return base_paths, raw_paths


def write_list(file_path: str, values: List[str]) -> None:
    with open(file_path, "w") as handle:
        for value in values:
            handle.write(value + "\n")


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    output_dir = args.output_dir or os.path.join(run_dir, "skipped_channels_paths")
    os.makedirs(output_dir, exist_ok=True)

    manifest_path = os.path.join(run_dir, "split_manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"split_manifest.json 不存在: {manifest_path}")

    manifest = load_manifest(manifest_path)
    deduped_total_ch = get_deduped_total_ch(run_dir)
    all_total_ch = set(manifest.keys())
    skipped_total_ch = sorted(all_total_ch - deduped_total_ch, key=lambda x: int(x))

    summary = {
        "run_dir": run_dir,
        "all_total_ch": sorted(all_total_ch, key=lambda x: int(x)),
        "deduped_total_ch": sorted(deduped_total_ch, key=lambda x: int(x)),
        "skipped_total_ch": skipped_total_ch,
        "groups": {},
    }

    for total_ch in skipped_total_ch:
        base_paths, raw_paths = collect_paths_from_group(manifest[total_ch])
        base_file = os.path.join(output_dir, f"skipped_{total_ch}ch_base_paths.txt")
        raw_file = os.path.join(output_dir, f"skipped_{total_ch}ch_raw_paths.txt")
        write_list(base_file, sorted(base_paths))
        write_list(raw_file, sorted(raw_paths))
        summary["groups"][f"{total_ch}ch"] = {
            "base_count": len(base_paths),
            "raw_count": len(raw_paths),
            "base_file": base_file,
            "raw_file": raw_file,
        }

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nExport completed: {output_dir}")


if __name__ == "__main__":
    main()


