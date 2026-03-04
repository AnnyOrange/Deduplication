"""
HighNA 分布式特征提取主程序

使用 Ray 进行多机多卡分布式推理
支持断点续传 & Bad Node 隔离

Usage:
    python main.py \
        --input_dir /path/to/json_shards \
        --output_dir /path/to/output
"""
import argparse
import os
import sys
import glob
import ray
import time
import torch

from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeRemainingColumn
from rich.console import Console

# ================= 环境路径配置 =================
current_dir = os.path.dirname(os.path.abspath(__file__))
SSL_PATH = os.path.abspath(os.path.join(current_dir, "../"))

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if SSL_PATH not in sys.path:
    sys.path.insert(0, SSL_PATH)
# ===============================================


def parse_args():
    """简化的参数解析 (HighNA 专用)"""
    parser = argparse.ArgumentParser(description="HighNA Distributed Feature Extraction")
    
    # 必需参数
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory containing JSON shards")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save output NPY files")
    
    # Ray 集群配置
    parser.add_argument("--ray_address", type=str, default="auto",
                        help="Ray address. 'auto' for local raylet, or 'ray://<head_ip>:10001'")
    
    # 推理配置
    parser.add_argument("--ar_strategy", type=str, choices=['crop', 'warp', 'tile'], default='crop',
                        help="Strategy for handling non-square aspect ratios")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for inference")
    
    # 资源配置
    parser.add_argument("--num_gpus", type=int, default=None,
                        help="Number of GPUs to use (default: all available)")
    parser.add_argument("--max_actors_per_node", type=int, default=2,
                        help="Maximum number of actors per node")
    parser.add_argument("--cpus_per_actor", type=int, default=32,
                        help="Number of CPUs per actor")
    parser.add_argument("--gpu_memory_threshold", type=float, default=0.5,
                        help="GPU memory threshold (0.0-1.0). GPUs above this are skipped.")
    parser.add_argument("--actor_startup_max_factor", type=float, default=2.0,
                        help="Max actor creation attempts = desired_count * factor")
    
    return parser.parse_args()


def get_output_filename(json_path: str) -> str:
    """生成输出文件名"""
    shard_name = os.path.splitext(os.path.basename(json_path))[0]
    return f"features_{shard_name}.npy"


def check_gpu_memory_usage(threshold: float = 0.5):
    """
    检查所有 GPU 的显存使用情况，返回可用 GPU 的索引列表
    
    Args:
        threshold: 显存使用阈值 (0.0-1.0)
    
    Returns:
        available_gpu_indices: 可用 GPU 索引列表
        gpu_info: GPU 信息字典
    """
    try:
        import pynvml
        pynvml.nvmlInit()
        use_pynvml = True
    except Exception:
        use_pynvml = False
        if not torch.cuda.is_available():
            return [], {}
    
    available_gpu_indices = []
    gpu_info = {}
    
    if use_pynvml:
        num_gpus = pynvml.nvmlDeviceGetCount()
        for gpu_id in range(num_gpus):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                
                total_memory = mem_info.total / (1024**3)
                used_memory = mem_info.used / (1024**3)
                usage_ratio = used_memory / total_memory if total_memory > 0 else 0.0
                
                gpu_info[gpu_id] = {
                    "used": used_memory,
                    "total": total_memory,
                    "usage_ratio": usage_ratio
                }
                
                if usage_ratio < threshold:
                    available_gpu_indices.append(gpu_id)
            except Exception as e:
                print(f"   ⚠️ Failed to check GPU {gpu_id}: {e}")
    else:
        num_gpus = torch.cuda.device_count()
        for gpu_id in range(num_gpus):
            try:
                total_memory = torch.cuda.get_device_properties(gpu_id).total_memory / (1024**3)
                reserved_memory = torch.cuda.memory_reserved(gpu_id) / (1024**3)
                usage_ratio = reserved_memory / total_memory if total_memory > 0 else 0.0
                
                gpu_info[gpu_id] = {
                    "used": reserved_memory,
                    "total": total_memory,
                    "usage_ratio": usage_ratio
                }
                
                if usage_ratio < threshold:
                    available_gpu_indices.append(gpu_id)
            except Exception as e:
                print(f"   ⚠️ Failed to check GPU {gpu_id}: {e}")
    
    return available_gpu_indices, gpu_info


def main():
    args = parse_args()
    console = Console()

    # Banner
    console.print("[bold cyan]" + "=" * 60 + "[/bold cyan]")
    console.print("[bold cyan]  HighNA Distributed Feature Extraction[/bold cyan]")
    console.print("[bold cyan]" + "=" * 60 + "[/bold cyan]")
    console.print(f"[bold yellow]  Input Dir: {args.input_dir}[/bold yellow]")
    console.print(f"[bold yellow]  Output Dir: {args.output_dir}[/bold yellow]")

    # 1. 检查 GPU 显存使用情况
    console.print(f"\n[bold green]🔍 Checking GPU Memory Usage...[/bold green]")
    console.print(f"   Memory threshold: {args.gpu_memory_threshold*100:.1f}%")
    
    available_gpu_indices, gpu_info = check_gpu_memory_usage(args.gpu_memory_threshold)
    
    for gpu_id, info in sorted(gpu_info.items()):
        status = "✅ Available" if gpu_id in available_gpu_indices else "❌ Skipped"
        console.print(f"   GPU {gpu_id}: {info['used']:.1f}GB / {info['total']:.1f}GB "
                     f"({info['usage_ratio']*100:.1f}%) - {status}")
    
    if not available_gpu_indices:
        console.print("[bold red]❌ No GPUs available! All GPUs exceed threshold.[/bold red]")
        return
    
    # 设置 CUDA_VISIBLE_DEVICES
    if available_gpu_indices != list(range(len(gpu_info))):
        cuda_visible_devices = ",".join(map(str, available_gpu_indices))
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        console.print(f"   [yellow]Setting CUDA_VISIBLE_DEVICES={cuda_visible_devices}[/yellow]")

    # 2. 初始化 Ray
    runtime_env = {
        "working_dir": current_dir,
        "env_vars": {
            "PYTHONPATH": f"{current_dir}:{SSL_PATH}:{os.getenv('PYTHONPATH', '')}",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        "excludes": ["*.pth", "*.npy", "output/", ".git/", "__pycache__/"]
    }
    
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        runtime_env["env_vars"]["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]

    console.print(f"\n[bold green]📡 Initializing Ray Cluster...[/bold green]")
    ray.init(address=args.ray_address, runtime_env=runtime_env, ignore_reinit_error=True)
    
    resources = ray.cluster_resources()
    num_gpus = int(resources.get("GPU", 0))
    available_cpus = int(resources.get("CPU", 0))
    
    console.print(f"   Cluster: {num_gpus} GPUs, {available_cpus} CPUs")

    if num_gpus <= 0:
        console.print("[bold red]❌ No GPUs available. Exiting.[/bold red]")
        return

    # 3. 扫描任务 & 断点续传
    console.print(f"\n[bold green]📂 Scanning input directory...[/bold green]")
    
    all_json_files = glob.glob(os.path.join(args.input_dir, "**/*.json"), recursive=True)
    
    if not all_json_files:
        console.print("[red]❌ No JSON files found![/red]")
        return

    console.print(f"   Found {len(all_json_files)} JSON files")
    os.makedirs(args.output_dir, exist_ok=True)
    
    existing_files = set(os.listdir(args.output_dir))
    tasks_to_run = []
    skipped_count = 0
    
    for f in all_json_files:
        target_name = get_output_filename(f)
        if target_name in existing_files:
            skipped_count += 1
        else:
            tasks_to_run.append(f)

    console.print(f"   Skipped: [yellow]{skipped_count}[/yellow] (Already processed)")
    console.print(f"   Remaining: [bold green]{len(tasks_to_run)}[/bold green]")

    if not tasks_to_run:
        console.print("\n[bold green]✅ All tasks completed![/bold green]")
        return

    # 4. 启动 Actors
    console.print(f"\n[bold green]🚀 Launching HighNA Actors...[/bold green]")
    
    from actors import HighNAActor
    
    # 计算 Actor 数量
    desired_actor_count = args.num_gpus if args.num_gpus else num_gpus
    desired_actor_count = min(desired_actor_count, num_gpus)
    
    # CPU 约束检查
    max_actors_by_cpu = available_cpus // args.cpus_per_actor
    if max_actors_by_cpu < desired_actor_count:
        console.print(f"   [yellow]CPU constrained: {desired_actor_count} -> {max_actors_by_cpu} actors[/yellow]")
        desired_actor_count = max_actors_by_cpu
    
    if desired_actor_count <= 0:
        console.print("[bold red]❌ Cannot launch any actors.[/bold red]")
        return
    
    console.print(f"   Target: {desired_actor_count} Actors")

    # 创建 Actors
    max_attempts = int(desired_actor_count * args.actor_startup_max_factor)
    actor_handles = []

    def _new_actor():
        return HighNAActor.options(num_cpus=args.cpus_per_actor).remote(
            batch_size=args.batch_size,
            gpu_memory_threshold=args.gpu_memory_threshold,
            num_workers=args.cpus_per_actor,
        )

    for _ in range(min(desired_actor_count, max_attempts)):
        actor_handles.append(_new_actor())

    # 健康检查
    console.print("   Health check (timeout=300s)...")
    healthy_actors = []
    ping_refs = [actor.ping.remote() for actor in actor_handles]
    
    ready, not_ready = ray.wait(ping_refs, num_returns=len(ping_refs), timeout=300)
    ref_to_actor = {ref: actor for ref, actor in zip(ping_refs, actor_handles)}
    
    for ref in ready:
        try:
            ray.get(ref)
            healthy_actors.append(ref_to_actor[ref])
        except Exception as e:
            console.print(f"   [yellow]Actor failed: {str(e)[:100]}[/yellow]")
    
    if not_ready:
        console.print(f"   [yellow]{len(not_ready)} actors timed out[/yellow]")

    # 限制每节点最大 Actor 数
    if args.max_actors_per_node < num_gpus and healthy_actors:
        node_info_refs = [actor.get_node_info.remote() for actor in healthy_actors]
        node_infos = []
        
        for i, ref in enumerate(node_info_refs):
            try:
                info = ray.get(ref, timeout=10)
                node_infos.append((i, info))
            except:
                node_infos.append((i, {"hostname": "unknown"}))
        
        # 统计每个节点的 Actor 数量
        node_counts = {}
        for actor_idx, info in node_infos:
            hostname = info["hostname"]
            if hostname not in node_counts:
                node_counts[hostname] = []
            node_counts[hostname].append(actor_idx)
        
        # 限制每个节点
        final_actors = []
        for hostname, actor_indices in node_counts.items():
            if len(actor_indices) > args.max_actors_per_node:
                console.print(f"   [yellow]{hostname}: {len(actor_indices)} -> {args.max_actors_per_node}[/yellow]")
                selected = actor_indices[:args.max_actors_per_node]
                final_actors.extend(selected)
                for idx in actor_indices[args.max_actors_per_node:]:
                    try:
                        ray.kill(healthy_actors[idx])
                    except:
                        pass
            else:
                final_actors.extend(actor_indices)
        
        healthy_actors = [healthy_actors[i] for i in final_actors]

    console.print(f"   Healthy Actors: [bold green]{len(healthy_actors)}[/bold green]")

    if not healthy_actors:
        console.print("[bold red]❌ No healthy actors![/bold red]")
        return

    # 建立 Actor -> Hostname 映射
    actor_to_hostname = {}
    valid_actors = []
    
    hostname_refs = [actor.get_node_info.remote() for actor in healthy_actors]
    ready_refs, _ = ray.wait(hostname_refs, num_returns=len(healthy_actors), timeout=30)
    
    for actor, ref in zip(healthy_actors, hostname_refs):
        if ref in ready_refs:
            try:
                info = ray.get(ref)
                actor_to_hostname[actor] = info['hostname']
                valid_actors.append(actor)
            except:
                pass

    if not valid_actors:
        console.print("[red]❌ No valid actors![/red]")
        return

    # 5. 执行调度循环 (Bad Node Isolation)
    console.print(f"\n[bold green]⚡ Processing {len(tasks_to_run)} shards...[/bold green]")

    idle_actors = list(valid_actors)
    pending_tasks = list(tasks_to_run)
    running_futures = {}
    
    bad_nodes = set()
    failed_shards = []
    success_count = 0
    total_images = 0
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("{task.completed}/{task.total}"),
        TextColumn("[red]Bad: {task.fields[bad_nodes]}[/red]"),
        TimeRemainingColumn(),
        console=console
    ) as progress:
        
        task_id = progress.add_task("Processing", total=len(tasks_to_run), bad_nodes=0)
        
        try:
            while pending_tasks or running_futures:
                # 1. 派发任务
                while idle_actors and pending_tasks:
                    actor = idle_actors.pop()
                    hostname = actor_to_hostname.get(actor, "unknown")
                    
                    # Bad Node 隔离
                    if hostname in bad_nodes:
                        continue
                    
                    shard_path = pending_tasks.pop()
                    future = actor.extract_shard.remote(shard_path, args.output_dir, args.ar_strategy)
                    running_futures[future] = (actor, shard_path)

                if not running_futures and not pending_tasks:
                    break

                # 2. 等待结果
                if running_futures:
                    done_refs, _ = ray.wait(list(running_futures.keys()), num_returns=1, timeout=1.0)
                else:
                    done_refs = []
                
                # 3. 处理结果
                for ref in done_refs:
                    actor, shard_path = running_futures.pop(ref)
                    hostname = actor_to_hostname.get(actor, "unknown")

                    try:
                        result = ray.get(ref)
                        status = result.get("status", "ERROR")

                        if status == "FATAL_MOUNT_ERROR":
                            # Bad Node 检测
                            console.print(f"   [bold red]🚫 Bad Node: {hostname}[/bold red]")
                            bad_nodes.add(hostname)
                            progress.update(task_id, bad_nodes=len(bad_nodes))
                            failed_shards.append((shard_path, "BAD_NODE"))

                        elif status == "SUCCESS":
                            success_count += 1
                            total_images += result.get("count", 0)
                            idle_actors.append(actor)
                            progress.advance(task_id)

                        else:
                            idle_actors.append(actor)
                            failed_shards.append((shard_path, status))
                            progress.advance(task_id)

                    except Exception as e:
                        console.print(f"   [red]Task crash: {e}[/red]")
                        failed_shards.append((shard_path, "CRASH"))
                        progress.advance(task_id)
                     
        except KeyboardInterrupt:
            console.print("[yellow]Interrupted by user.[/yellow]")
            raise

    # 6. 总结
    console.print("\n" + "=" * 60)
    console.print("[bold green]✅ Processing Complete![/bold green]")
    console.print(f"   Successful: {success_count}")
    console.print(f"   Failed: {len(failed_shards)}")
    console.print(f"   Bad Nodes: {len(bad_nodes)}")
    if bad_nodes:
        console.print(f"   [red]Blacklisted: {list(bad_nodes)}[/red]")
    console.print(f"   Total images: {total_images}")
    console.print(f"   Output: {args.output_dir}")
    console.print("=" * 60)
    
    # 保存失败日志
    if failed_shards:
        log_path = os.path.join(args.output_dir, "failed_shards.log")
        with open(log_path, "w") as f:
            for path, reason in failed_shards:
                f.write(f"{path}\t{reason}\n")
        console.print(f"   Failed log: {log_path}")


if __name__ == "__main__":
    main()
