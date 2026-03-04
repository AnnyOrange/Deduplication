#!/usr/bin/env python3
"""统计 dedup kept 列表对应的原始文件总大小 (包含 rich 进度条和帧数对齐)"""
import argparse
import glob
import json
import os
import re
from typing import Dict, Iterable, List, Set, Tuple

import psycopg2
# 引入 rich 进度条和美化组件
from rich import print as rprint
from rich import print_json
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

EXCLUDE_PATTERN_PARSED = (
    r"(SRDTrans-main|Simulation|Sparse2pSAM_Simulation|reconstruction|DeepCAD|for_denoise|Unet|实验|"
    r"denoise|simu|重建代码|unet|rcan|0-JYS/lf_restore/experiments|0-WXC/ImagePro|0-WXC/CY|rec|"
    r"denoising|serenet|epoch|fake|Reconstruction|codeRelease|labviewtest|biastest|Field-angle-energyTest|"
    r"beads|0-WSD/20250731_test|0-WSD/20250417_PMTdata|Calibrate|20250222_offsetData|systemCalibrate|"
    r"Large2pSAM_AngleTest|flutest|Large2pSAM_ResolutionTest|0-WSD/20250416_PMTdata|biderectionTest|"
    r"2pCOSMIC_systemTest|offsetTest|2pCOSM_SystemTest|system-test|maichong|zScan|yingguang|0-WSD/20250701|"
    r"LEAO/Fig_HighOrderZern|0-WXC/center_view0316|bead|PSF|psf|Zscan|calibration)"
)
EXCLUDE_SQL_ORIGINAL = (
    "file_path NOT LIKE '%%mask%%' AND "
    "file_path NOT LIKE '%%flow%%' AND "
    "file_path NOT LIKE '%%idr0065%%' AND "
    "file_path NOT LIKE '%%labels%%' AND "
    "file_path NOT LIKE '%%#GT%%' AND "
    "file_path NOT LIKE '%%idr0157%%'"
)

FRAME_SUFFIX_RE = re.compile(r"#frame\d+$")
CH_SUFFIX_RE = re.compile(r"#ch\d+$")


def parse_args():
    parser = argparse.ArgumentParser(description="Compute kept file-size report with frame-level accuracy")
    parser.add_argument("--output_root", type=str, required=True, help="output 根目录")
    parser.add_argument("--eps", type=str, default="0.01", help="目标 eps，如 0.01")
    parser.add_argument(
        "--filter_keywords",
        type=str,
        default="",  # 默认改为空，统计所有
        help="逗号分隔，仅统计路径中包含这些关键字的条目(不区分大小写)。设为空则统计所有。",
    )
    parser.add_argument(
        "--include_dirs",
        type=str,
        default="",
        help="可选：逗号分隔，仅统计这些子目录名；默认自动扫描 output_root 下所有包含 kept 文件的目录",
    )
    parser.add_argument(
        "--source_mode",
        type=str,
        default="auto",
        choices=["auto", "parsed", "original"],
        help="auto: 先查 parsed 再查 original；或强制单表查询",
    )
    parser.add_argument("--parsed_dirs", type=str, default="", help="逗号分隔：属于 parsed 的子目录名")
    parser.add_argument("--original_dirs", type=str, default="", help="逗号分隔：属于 original 的子目录名")
    parser.add_argument("--db_host", type=str, default="172.16.0.217")
    parser.add_argument("--db_port", type=str, default="5432")
    parser.add_argument("--db_name", type=str, default="postgres")
    parser.add_argument("--db_user", type=str, default="postgres")
    parser.add_argument("--db_password", type=str, default="pW5^sL9&hJmZ1!uN")
    parser.add_argument("--report_json", type=str, default=None)
    return parser.parse_args()


def split_csv(text: str) -> List[str]:
    # 修复 NoneType 报错：增加安全判断
    if not text or str(text).lower() == "none":
        return []
    return [x.strip() for x in text.split(",") if x.strip()]


def group_kept_files(output_root: str, eps: str) -> Dict[str, Dict[str, List[str]]]:
    groups = {}
    for root, dirs, files in os.walk(output_root):
        for file in files:
            if file == f"final_kept_base_ids_eps{eps}.txt" or file == f"kept_paths_eps{eps}.txt":
                rel_path = os.path.relpath(root, output_root)
                parts = [] if rel_path == "." else rel_path.split(os.sep)

                if "reduce" in parts:
                    idx = parts.index("reduce")
                    exp_parts = parts[:idx] + parts[idx+1:]
                    exp_name = "/".join(exp_parts) if exp_parts else "."
                    file_type = "final" if file.startswith("final") else "direct"
                elif "map" in parts:
                    idx = parts.index("map")
                    exp_parts = parts[:idx]
                    if len(parts) > idx + 1:
                        exp_parts.extend(parts[idx+1:-1])
                    exp_name = "/".join(exp_parts) if exp_parts else "."
                    file_type = "map"
                else:
                    exp_name = rel_path
                    file_type = "final" if file.startswith("final") else "direct"

                if exp_name not in groups:
                    groups[exp_name] = {"final": [], "map": [], "direct": []}
                groups[exp_name][file_type].append(os.path.join(root, file))
    return groups


def collect_kept_files(folder: str, eps: str) -> List[str]:
    final_files, map_files, direct_files = [], [], []
    for root, _, files in os.walk(folder):
        parts = root.split(os.sep)
        for f in files:
            if f == f"final_kept_base_ids_eps{eps}.txt":
                final_files.append(os.path.join(root, f))
            elif f == f"kept_paths_eps{eps}.txt":
                if "map" in parts: map_files.append(os.path.join(root, f))
                else: direct_files.append(os.path.join(root, f))
    
    if final_files: return sorted(final_files)
    if direct_files: return sorted(direct_files)
    return sorted(map_files)


def read_kept_info(files: Iterable[str], keywords: List[str]) -> Dict[str, Set[str]]:
    kept_info: Dict[str, Set[str]] = {}
    lower_keywords = [k.lower() for k in keywords] if keywords else []
    
    for file_path in files:
        with open(file_path, "r") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                
                if lower_keywords:
                    text_lower = text.lower()
                    if not any(k in text_lower for k in lower_keywords):
                        continue
                
                frame_match = FRAME_SUFFIX_RE.search(text)
                frame_str = frame_match.group() if frame_match else "ALL"
                
                base_value = CH_SUFFIX_RE.sub("", text)
                base_value = FRAME_SUFFIX_RE.sub("", base_value)
                
                if base_value not in kept_info:
                    kept_info[base_value] = set()
                kept_info[base_value].add(frame_str)
                
    return kept_info


def fetch_db_info(cursor, paths: List[str], source_type: str) -> Dict[str, Tuple[int, int]]:
    if not paths: return {}
    if source_type == "parsed":
        query = f"""
            SELECT file_path, file_size_bytes, COALESCE(count, t, 1)
            FROM original_image_all_2p_parsed
            WHERE file_path = ANY(%s)
              AND file_path !~* %s
        """
        cursor.execute(query, (paths, EXCLUDE_PATTERN_PARSED))
    else:
        query = f"""
            SELECT file_path, file_size_bytes, COALESCE(count, t, 1)
            FROM original_images_all
            WHERE file_path = ANY(%s)
              AND {EXCLUDE_SQL_ORIGINAL}
        """
        cursor.execute(query, (paths,))
    
    return {row[0]: (int(row[1]), int(row[2])) for row in cursor.fetchall() if row[1] is not None}


def fetch_sizes_auto(cursor, paths: List[str]) -> Tuple[Dict[str, Tuple[int, int]], int, int]:
    parsed_map = fetch_db_info(cursor, paths, "parsed")
    missing = [p for p in paths if p not in parsed_map]
    original_map = fetch_db_info(cursor, missing, "original") if missing else {}
    merged = dict(parsed_map)
    merged.update(original_map)
    return merged, len(parsed_map), len(original_map)


def fetch_sizes_in_batches(cursor, paths: List[str], source_type: str, batch_size: int = 5000, 
                           progress: Progress = None, task_id=None) -> Dict[str, Tuple[int, int]]:
    sorted_paths = sorted(paths)
    db_map: Dict[str, Tuple[int, int]] = {}
    for start in range(0, len(sorted_paths), batch_size):
        batch = sorted_paths[start : start + batch_size]
        db_map.update(fetch_db_info(cursor, batch, source_type))
        if progress and task_id is not None:
            progress.advance(task_id, len(batch))
    return db_map


def fetch_sizes_auto_in_batches(cursor, paths: List[str], batch_size: int = 5000, 
                                progress: Progress = None, task_id=None) -> Tuple[Dict[str, Tuple[int, int]], int, int]:
    sorted_paths = sorted(paths)
    merged_map: Dict[str, Tuple[int, int]] = {}
    parsed_hits = 0
    original_hits = 0
    for start in range(0, len(sorted_paths), batch_size):
        batch = sorted_paths[start : start + batch_size]
        batch_map, p_hits, o_hits = fetch_sizes_auto(cursor, batch)
        merged_map.update(batch_map)
        parsed_hits += p_hits
        original_hits += o_hits
        if progress and task_id is not None:
            progress.advance(task_id, len(batch))
    return merged_map, parsed_hits, original_hits


def summarize(name: str, kept_info: Dict[str, Set[str]], db_info: Dict[str, Tuple[int, int]]) -> Dict[str, object]:
    found_count = 0
    total_size = 0.0
    total_frames_kept = 0
    
    for base_path, frames in kept_info.items():
        if "ALL" in frames:
            total_frames_kept += 1 
        else:
            total_frames_kept += len(frames)
            
        if base_path in db_info:
            found_count += 1
            file_size, count = db_info[base_path]
            if count <= 0: count = 1
            
            if "ALL" in frames:
                total_size += file_size
            else:
                num_frames_kept = len(frames)
                size_per_frame = file_size / count
                add_size = min(file_size, size_per_frame * num_frames_kept)
                total_size += add_size
                
    missing_count = len(kept_info) - found_count
    
    return {
        "group": name,
        "matched_kept_frames": total_frames_kept,  # 这里的数字应当和 908 强相关
        "unique_kept_base_files": len(kept_info),  # 这是原始 tiff 文件的物理数量
        "found_in_db": found_count,
        "missing_in_db": missing_count,
        "total_size_bytes": int(total_size),
        "total_size_gb": round(total_size / (1024**3), 6),
    }


def main():
    args = parse_args()
    parsed_dirs = split_csv(args.parsed_dirs)
    original_dirs = split_csv(args.original_dirs)
    include_dirs = split_csv(args.include_dirs)
    filter_keywords = split_csv(args.filter_keywords)

    conn = psycopg2.connect(
        dbname=args.db_name,
        user=args.db_user,
        password=args.db_password,
        host=args.db_host,
        port=args.db_port,
    )
    cursor = conn.cursor()
    results = []
    
    # 启动 rich 进度条上下文
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        "•",
        TimeElapsedColumn(),
        "•",
        TimeRemainingColumn(),
    ) as progress:
        
        if parsed_dirs or original_dirs:
            total_dirs = len(parsed_dirs) + len(original_dirs)
            main_task = progress.add_task("[cyan]Processing Manual Dirs...", total=total_dirs)
            
            for directory_name in parsed_dirs:
                folder = os.path.join(args.output_root, directory_name)
                kept_files = collect_kept_files(folder, args.eps)
                if kept_files:
                    kept_info = read_kept_info(kept_files, filter_keywords)
                    paths_list = list(kept_info.keys())
                    db_task = progress.add_task(f"[green]Query DB: {directory_name}", total=len(paths_list))
                    db_info = fetch_sizes_in_batches(cursor, paths_list, "parsed", progress=progress, task_id=db_task)
                    progress.remove_task(db_task)
                    results.append(summarize(f"parsed::{directory_name}", kept_info, db_info))
                progress.advance(main_task)

            for directory_name in original_dirs:
                folder = os.path.join(args.output_root, directory_name)
                kept_files = collect_kept_files(folder, args.eps)
                if kept_files:
                    kept_info = read_kept_info(kept_files, filter_keywords)
                    paths_list = list(kept_info.keys())
                    db_task = progress.add_task(f"[green]Query DB: {directory_name}", total=len(paths_list))
                    db_info = fetch_sizes_in_batches(cursor, paths_list, "original", progress=progress, task_id=db_task)
                    progress.remove_task(db_task)
                    results.append(summarize(f"original::{directory_name}", kept_info, db_info))
                progress.advance(main_task)
        
        else:
            experiment_groups = group_kept_files(args.output_root, args.eps)
            if not experiment_groups:
                raise ValueError(f"在 {args.output_root} 下未找到 eps={args.eps} 的 kept/final 文件。")

            main_task = progress.add_task("[cyan]Processing Experiments...", total=len(experiment_groups))

            for exp_name in sorted(experiment_groups.keys()):
                file_dict = experiment_groups[exp_name]
                if include_dirs:
                    if not any(exp_name == d or exp_name.startswith(d + "/") for d in include_dirs):
                        progress.advance(main_task)
                        continue

                if file_dict["final"]: kept_files = file_dict["final"]
                elif file_dict["direct"]: kept_files = file_dict["direct"]
                else: kept_files = file_dict["map"]

                if not kept_files: 
                    progress.advance(main_task)
                    continue

                kept_info = read_kept_info(kept_files, filter_keywords)
                paths_list = list(kept_info.keys())
                if not paths_list:
                    progress.advance(main_task)
                    continue

                # 为当前实验的数据库查询创建子进度条
                db_task = progress.add_task(f"[green]Query DB: {exp_name}", total=len(paths_list))

                if args.source_mode == "parsed":
                    db_info = fetch_sizes_in_batches(cursor, paths_list, "parsed", progress=progress, task_id=db_task)
                    row = summarize(f"parsed::{exp_name}", kept_info, db_info)
                elif args.source_mode == "original":
                    db_info = fetch_sizes_in_batches(cursor, paths_list, "original", progress=progress, task_id=db_task)
                    row = summarize(f"original::{exp_name}", kept_info, db_info)
                else:
                    db_info, p_hits, o_hits = fetch_sizes_auto_in_batches(cursor, paths_list, progress=progress, task_id=db_task)
                    row = summarize(f"auto::{exp_name}", kept_info, db_info)
                    row["auto_hits_parsed"] = p_hits
                    row["auto_hits_original"] = o_hits
                
                # 查询完成后清理子进度条
                progress.remove_task(db_task)
                    
                row["kept_file_count"] = len(kept_files)
                results.append(row)
                
                # 更新主进度条
                progress.advance(main_task)

    cursor.close()
    conn.close()

    grand_total = sum(item["total_size_bytes"] for item in results)
    report = {
        "eps": args.eps,
        "output_root": args.output_root,
        "results": results,
        "grand_total_size_bytes": grand_total,
        "grand_total_size_gb": round(grand_total / (1024**3), 6),
    }

    report_path = args.report_json or os.path.join(
        args.output_root, f"kept_size_report_frames_eps{args.eps}.json"
    )
    with open(report_path, "w") as handle:
        json.dump(report, handle, indent=2)
    
    # 使用 rich 美化输出结果
    rprint(f"\n[bold green]✅ Report successfully saved to:[/bold green] [underline cyan]{report_path}[/underline cyan]\n")
    print_json(data=report)


if __name__ == "__main__":
    main()