#!/usr/bin/env python3
"""统计 dedup kept 列表对应的原始文件总大小 (仅匹配 original_images_all 并且忽略 highna/slfm)。"""
import argparse
import json
import os
import re
from typing import Dict, Iterable, List, Set

import psycopg2
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn


# 新增了对 highna 和 slfm 的忽略过滤 (使用 ILIKE 忽略大小写)
EXCLUDE_SQL_ORIGINAL = (
    "file_path NOT ILIKE '%%mask%%' AND "
    "file_path NOT ILIKE '%%flow%%' AND "
    "file_path NOT ILIKE '%%idr0065%%' AND "
    "file_path NOT ILIKE '%%labels%%' AND "
    "file_path NOT LIKE '%%#GT%%' AND "
    "file_path NOT ILIKE '%%idr0157%%' AND "
    "file_path NOT ILIKE '%%highna%%' AND "
    "file_path NOT ILIKE '%%slfm%%'"
)

FRAME_SUFFIX_RE = re.compile(r"#frame\d+$")
CH_SUFFIX_RE = re.compile(r"#ch\d+$")


def parse_args():
    parser = argparse.ArgumentParser(description="Compute kept file-size report from output folders (original_images_all only)")
    parser.add_argument("--output_root", type=str, required=True, help="output 根目录")
    parser.add_argument("--eps", type=str, default="0.01", help="目标 eps，如 0.01")
    parser.add_argument(
        "--include_dirs",
        type=str,
        default="",
        help="可选：逗号分隔，仅统计这些子目录名；默认自动扫描 output_root 下所有包含 kept 文件的目录",
    )
    parser.add_argument("--db_host", type=str, default="172.16.0.217")
    parser.add_argument("--db_port", type=str, default="5432")
    parser.add_argument("--db_name", type=str, default="postgres")
    parser.add_argument("--db_user", type=str, default="postgres")
    parser.add_argument("--db_password", type=str, default="pW5^sL9&hJmZ1!uN")
    parser.add_argument(
        "--report_json",
        type=str,
        default=None,
        help="报告输出路径，默认 output_root/kept_size_report_eps{eps}.json",
    )
    parser.add_argument(
        "--missing_paths_dir",
        type=str,
        default=None,
        help="缺失路径输出目录，默认 output_root/missing_paths_eps{eps}",
    )
    parser.add_argument(
        "--missing_sample_limit",
        type=int,
        default=200,
        help="JSON 中保留的 missing 路径样例数",
    )
    return parser.parse_args()


def split_csv(text: str) -> List[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def normalize_base_path(path_text: str) -> str:
    path_value = path_text.strip()
    path_value = CH_SUFFIX_RE.sub("", path_value)
    path_value = FRAME_SUFFIX_RE.sub("", path_value)
    return path_value


def group_kept_files(output_root: str, eps: str) -> Dict[str, Dict[str, List[str]]]:
    """
    扫描目录，找出所有的 kept 列表文件，并将它们按逻辑实验分组。
    """
    groups = {}
    for root, dirs, files in os.walk(output_root):
        for file in files:
            rel_path = os.path.relpath(root, output_root)
            parts = [] if rel_path == "." else rel_path.split(os.sep)
            file_type = None
            exp_name = None

            if file in {f"final_kept_base_ids_eps{eps}.txt", f"kept_paths_eps{eps}.txt"}:
                # 动态确定归属的逻辑实验名称 (实验组)
                if "reduce" in parts:
                    idx = parts.index("reduce")
                    exp_parts = parts[:idx] + parts[idx + 1 :]
                    exp_name = "/".join(exp_parts) if exp_parts else "."
                    file_type = "final" if file.startswith("final") else "direct"
                elif "map" in parts:
                    idx = parts.index("map")
                    exp_parts = parts[:idx]
                    if len(parts) > idx + 1:
                        exp_parts.extend(parts[idx + 1 : -1])
                    exp_name = "/".join(exp_parts) if exp_parts else "."
                    file_type = "map"
                else:
                    exp_name = rel_path
                    file_type = "final" if file.startswith("final") else "direct"

            elif file.startswith("skipped_") and file.endswith("_base_paths.txt") and "skipped_channels_paths" in parts:
                idx = parts.index("skipped_channels_paths")
                exp_parts = parts[:idx]
                exp_name = "/".join(exp_parts) if exp_parts else "."
                file_type = "skipped"

            if not file_type or exp_name is None:
                continue

            if exp_name not in groups:
                groups[exp_name] = {"final": [], "map": [], "direct": [], "skipped": []}

            groups[exp_name][file_type].append(os.path.join(root, file))
    return groups


def read_unique_paths(files: Iterable[str]) -> Set[str]:
    unique_paths: Set[str] = set()
    for file_path in files:
        with open(file_path, "r") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                unique_paths.add(normalize_base_path(text))
    return unique_paths


def fetch_sizes_original(cursor, paths: List[str]) -> Dict[str, int]:
    query = f"""
        SELECT file_path, file_size_bytes
        FROM original_images_all
        WHERE file_path = ANY(%s)
          AND {EXCLUDE_SQL_ORIGINAL}
    """
    cursor.execute(query, (paths,))
    return {row[0]: int(row[1]) for row in cursor.fetchall() if row[1] is not None}


def fetch_sizes_in_batches(cursor, paths: Set[str], progress: Progress, task_id: int, batch_size: int = 10000) -> Dict[str, int]:
    sorted_paths = sorted(paths)
    size_map: Dict[str, int] = {}
    for start in range(0, len(sorted_paths), batch_size):
        batch = sorted_paths[start : start + batch_size]
        size_map.update(fetch_sizes_original(cursor, batch))
        # 推进 rich 的子任务进度
        progress.update(task_id, advance=len(batch))
    return size_map


def summarize(
    name: str,
    paths: Set[str],
    size_map: Dict[str, int],
    missing_paths: List[str],
    missing_file: str,
    missing_sample_limit: int,
) -> Dict[str, object]:
    found_count = len(size_map)
    missing_count = len(paths) - found_count
    total_size = sum(size_map.values())
    return {
        "group": name,
        "unique_kept_paths": len(paths),
        "found_in_db": found_count,
        "missing_in_db": missing_count,
        "total_size_bytes": total_size,
        "total_size_gb": round(total_size / (1024**3), 6),
        "missing_paths_file": missing_file,
        "missing_paths_sample": missing_paths[:missing_sample_limit],
    }


def build_safe_name(name: str) -> str:
    safe = name.replace("::", "__").replace("/", "__")
    safe = safe.replace("\\", "__").replace(" ", "_")
    return safe


def main():
    args = parse_args()
    include_dirs = split_csv(args.include_dirs)
    missing_paths_dir = args.missing_paths_dir or os.path.join(
        args.output_root, f"missing_paths_eps{args.eps}"
    )
    os.makedirs(missing_paths_dir, exist_ok=True)

    console = Console()
    console.print(f"[bold blue]Connecting to Postgres DB ({args.db_host}:{args.db_port})...[/bold blue]")

    conn = psycopg2.connect(
        dbname=args.db_name,
        user=args.db_user,
        password=args.db_password,
        host=args.db_host,
        port=args.db_port,
    )
    cursor = conn.cursor()

    console.print(f"[bold blue]Scanning {args.output_root} for kept files (eps={args.eps})...[/bold blue]")
    experiment_groups = group_kept_files(args.output_root, args.eps)
    
    if not experiment_groups:
        console.print(f"[bold red]在 {args.output_root} 下未找到 eps={args.eps} 的 kept/final 文件。[/bold red]")
        return

    results = []

    # 预先筛选任务用于正确计算进度条的 Total
    exp_names = sorted(experiment_groups.keys())
    filtered_exps = []
    for exp_name in exp_names:
        if include_dirs and not any(exp_name == d or exp_name.startswith(d + "/") for d in include_dirs):
            continue
        filtered_exps.append(exp_name)

    # 实例化 rich progress
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        
        main_task = progress.add_task("[cyan]Overall Progress...", total=len(filtered_exps))

        for exp_name in filtered_exps:
            file_dict = experiment_groups[exp_name]

            # 选择合适的文件集合，避免 final 和 map 混用导致高估。
            # skipped_*_base_paths 是未纳入去重但应保留的路径，需要并入 kept。
            if file_dict["final"]:
                kept_files = file_dict["final"] + file_dict["skipped"]
            elif file_dict["direct"]:
                kept_files = file_dict["direct"] + file_dict["skipped"]
            else:
                kept_files = file_dict["map"] + file_dict["skipped"]

            if not kept_files:
                progress.update(main_task, advance=1)
                continue

            paths = read_unique_paths(kept_files)
            
            # 创建分批查询的子任务进度条
            db_task = progress.add_task(f"[green]Querying: {exp_name}", total=len(paths))
            
            # 仅仅使用 original_images_all 去做查询
            size_map = fetch_sizes_in_batches(cursor, paths, progress, db_task)

            missing_paths = sorted(paths - set(size_map.keys()))
            group_name = f"original::{exp_name}"
            missing_file = os.path.join(
                missing_paths_dir, f"{build_safe_name(group_name)}_missing.txt"
            )
            with open(missing_file, "w") as f:
                for p in missing_paths:
                    f.write(p + "\n")

            row = summarize(
                group_name,
                paths,
                size_map,
                missing_paths,
                missing_file,
                args.missing_sample_limit,
            )
            row["kept_file_count"] = len(kept_files)
            row["kept_file_breakdown"] = {
                "final": len(file_dict["final"]),
                "direct": len(file_dict["direct"]),
                "map": len(file_dict["map"]),
                "skipped": len(file_dict["skipped"]),
            }
            results.append(row)

            # 查询完成后移除子任务进度条，保持输出清爽，并步进主进度
            progress.remove_task(db_task)
            progress.update(main_task, advance=1)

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
        args.output_root, f"kept_size_report_eps{args.eps}.json"
    )
    with open(report_path, "w") as handle:
        json.dump(report, handle, indent=2)
        
    console.print("\n[bold green]=== Analysis Complete ===[/bold green]")
    console.print(f"Total Unique Experiments: {len(results)}")
    console.print(f"Grand Total Size (GB): [bold yellow]{report['grand_total_size_gb']}[/bold yellow]")
    console.print(f"Report JSON saved to: [underline]{report_path}[/underline]")


if __name__ == "__main__":
    main()