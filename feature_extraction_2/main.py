"""
SigLIP2 分布式特征提取主程序

使用 Ray 进行多机多卡分布式推理
支持断点续传

Usage:
    python main.py \
        --input_dir /path/to/json_shards \
        --output_dir /path/to/output \
        --ar_strategy crop
"""
import os
import sys
import glob
import ray
from rich.console import Console
from config import parse_args, get_default_dirs, get_output_filename, build_input_dirs
from scheduler import create_actors, run_tasks

# ================= 环境路径配置 =================
current_dir = os.path.dirname(os.path.abspath(__file__))
SSL_PATH = os.path.abspath(os.path.join(current_dir, "../"))

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if SSL_PATH not in sys.path:
    sys.path.insert(0, SSL_PATH)
# ===============================================


def scan_tasks(input_dir: str, output_dir: str, console: Console):
    """
    扫描任务并过滤已完成的
    
    Returns:
        (tasks_to_run, skipped_count)
    """
    console.print(f"\n[bold green]📂 Scanning input directory...[/bold green]")
    console.print(f"   Input: {input_dir}")
    
    all_json_files = glob.glob(os.path.join(input_dir, "**/*.json"), recursive=True)
    
    if not all_json_files:
        console.print("[red]❌ No JSON files found![/red]")
        return [], 0

    console.print(f"   Found {len(all_json_files)} JSON files")
    console.print(f"\n[bold green]🔍 Checking existing outputs...[/bold green]")
    console.print(f"   Output: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    tasks_to_run = []
    skipped_count = 0
    
    existing_files = set(os.listdir(output_dir))

    for f in all_json_files:
        target_name = get_output_filename(f)
        if target_name in existing_files:
            skipped_count += 1
    else:
            tasks_to_run.append(f)

    console.print(f"   Total Shards: {len(all_json_files)}")
    console.print(f"   Skipped: [yellow]{skipped_count}[/yellow] (Already processed)")
    console.print(f"   Remaining: [bold green]{len(tasks_to_run)}[/bold green]")
    
    return tasks_to_run, skipped_count


def scan_tasks_multi(input_dirs: list[str], output_dir: str, console: Console):
    """扫描多个输入目录并统一过滤已完成任务。"""
    all_tasks: list[str] = []
    total_skipped = 0
    for input_dir in input_dirs:
        tasks_to_run, skipped_count = scan_tasks(input_dir, output_dir, console)
        all_tasks.extend(tasks_to_run)
        total_skipped += skipped_count
    return all_tasks, total_skipped


def main():
    args = parse_args()
    console = Console()

    # 应用默认目录与批量目录模式
    base_defaults = get_default_dirs(args.input_channels)
    input_dirs = []
    if args.input_root and args.channel_list:
        input_dirs = build_input_dirs(args.input_root, args.channel_list)
    elif args.input_dir is not None:
        input_dirs = [args.input_dir]
    else:
        input_dirs = [base_defaults["input"]]

    args.input_dir = input_dirs[0]
    if args.output_dir is None:
        args.output_dir = base_defaults["output"]

    console.print("[bold cyan]" + "=" * 60 + "[/bold cyan]")
    console.print("[bold cyan]  SigLIP2 Distributed Feature Extraction[/bold cyan]")
    console.print("[bold cyan]" + "=" * 60 + "[/bold cyan]")
    console.print(f"[bold yellow]  Input Channels: {args.input_channels} ({'Grayscale' if args.input_channels == 1 else 'RGB'})[/bold yellow]")
    if len(input_dirs) == 1:
        console.print(f"[bold yellow]  Input Dir: {input_dirs[0]}[/bold yellow]")
    else:
        console.print(f"[bold yellow]  Input Dirs: {len(input_dirs)} folders[/bold yellow]")
        console.print(f"[bold yellow]  Channel List: {args.channel_list}[/bold yellow]")
    console.print(f"[bold yellow]  Output Dir: {args.output_dir}[/bold yellow]")

    # 1. 初始化 Ray
    runtime_env = {
        "working_dir": current_dir,
        "env_vars": {
            "PYTHONPATH": f"{current_dir}:{SSL_PATH}:{os.getenv('PYTHONPATH', '')}",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        "excludes": ["*.pth", "*.npy", "output/", ".git/", "__pycache__/"]
    }

    console.print(f"\n[bold green]📡 Initializing Ray Cluster...[/bold green]")
    ray.init(address=args.ray_address, runtime_env=runtime_env, ignore_reinit_error=True)
    
    resources = ray.cluster_resources()
    num_gpus = int(resources.get("GPU", 0))
    available_cpus = int(resources.get("CPU", 0))
    
    console.print(f"   Cluster Resources: {resources}")
    console.print(f"   Detected [bold blue]{num_gpus} GPUs[/bold blue]")
    console.print(f"   Detected [bold blue]{available_cpus} CPUs[/bold blue]")

    if num_gpus <= 0:
        console.print("[bold red]❌ No GPUs available. Exiting.[/bold red]")
        return
    
    # 2. 扫描任务
    tasks_to_run, skipped_count = scan_tasks_multi(input_dirs, args.output_dir, console)

    if not tasks_to_run:
        console.print("\n[bold green]✅ All tasks completed! Nothing to do.[/bold green]")
        return

    # 3. 启动 Actors
    console.print(f"\n[bold green]🚀 Launching Actors...[/bold green]")
    
    # 计算 Actor 数量
    num_actors = args.num_gpus if args.num_gpus else num_gpus
    num_actors = min(num_actors, num_gpus)
    
    # 检查 CPU 约束
    max_actors_by_cpu = available_cpus // args.cpus_per_actor
    if max_actors_by_cpu < num_actors:
        console.print(f"   [yellow]CPU constrained: {num_actors} -> {max_actors_by_cpu} actors[/yellow]")
        num_actors = max_actors_by_cpu
    
    if num_actors <= 0:
        console.print("[bold red]❌ Cannot launch any actors. Check resources.[/bold red]")
        return
    
    actors = create_actors(num_actors, args.cpus_per_actor, args.batch_size, console)

    # 4. 执行任务调度
    console.print(f"\n[bold green]⚡ Processing {len(tasks_to_run)} shards...[/bold green]")
    
    success_count, failed_shards, total_images = run_tasks(
        actors, tasks_to_run, args.output_dir, args.ar_strategy, console
    )

    # 5. 总结
    console.print("\n" + "=" * 60)
    console.print("[bold green]✅ Processing Complete![/bold green]")
    console.print(f"   Successful shards: {success_count}")
    console.print(f"   Failed shards: {len(failed_shards)}")
    console.print(f"   Total images processed: {total_images}")
    console.print(f"   Output directory: {args.output_dir}")
    console.print("=" * 60)
    
    # 写入失败日志
    if failed_shards:
        log_path = os.path.join(args.output_dir, "failed_shards.log")
        with open(log_path, "w") as f:
            for path, reason in failed_shards:
                f.write(f"{path}\t{reason}\n")
        console.print(f"   Failed tasks saved to: {log_path}")


if __name__ == "__main__":
    main()
