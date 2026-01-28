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
import argparse
import os
import sys
import glob
import ray
import numpy as np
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
    parser = argparse.ArgumentParser(description="Distributed SigLIP2 Feature Extraction")
    parser.add_argument(
        "--ray_address",
        type=str,
        default="auto",
        help="Ray address. Use 'auto' to connect via local raylet; or use Ray Client like 'ray://<head_ip>:10001' to submit from a non-Ray node.",
    )
    parser.add_argument("--input_channels", type=int, choices=[1, 3], default=1,
                        help="Input image channels: 1 for grayscale, 3 for RGB. Default: 1 (grayscale)")
    parser.add_argument("--data_type", type=str, choices=['normal', 'slfm'], default='normal',
                        help="Data type: 'normal' for standard images, 'slfm' for 2P multi-frame stacks. Default: normal")
    parser.add_argument("--input_dir", type=str, default=None, 
                        help="Directory containing JSON shards. Default: auto-select based on --input_channels")
    parser.add_argument("--output_dir", type=str, default=None, 
                        help="Directory to save output NPY files. Default: auto-select based on --input_channels")
    parser.add_argument("--ar_strategy", type=str, choices=['crop', 'warp', 'tile'], default='crop',
                        help="Strategy for handling non-square aspect ratios")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for inference")
    parser.add_argument("--use_prefetch", action="store_true",
                        help="Use prefetch actor for better IO overlap")
    parser.add_argument("--max_actors_per_node", type=int, default=2,
                        help="Maximum number of actors per node")
    parser.add_argument("--cpus_per_actor", type=int, default=32,
                        help="Number of CPUs per actor")
    parser.add_argument("--num_gpus", type=int, default=None,
        help="Number of GPUs to use (default: use all available GPUs)")
    parser.add_argument("--gpu_memory_threshold", type=float, default=0.5,
        help="GPU memory usage threshold (0.0-1.0). GPUs with memory usage above this will be skipped. Default: 0.5 (50%%)")
    parser.add_argument("--actor_startup_max_factor", type=float, default=2.0,
        help="Max actor creation attempts factor. Total attempts = desired_actor_count * factor. Default: 3.0")
    return parser.parse_args()


def get_output_filename(json_path: str) -> str:
    """生成输出文件名，与 actors.py 中的逻辑保持一致"""
    shard_name = os.path.splitext(os.path.basename(json_path))[0]
    return f"features_{shard_name}.npy"


def check_gpu_memory_usage(threshold: float = 0.5):
    """
    检查所有 GPU 的显存使用情况，返回可用 GPU 的索引列表
    使用 pynvml 获取真实的 GPU 显存使用情况（包括其他进程）
    
    Args:
        threshold: 显存使用阈值 (0.0-1.0)，超过此阈值的 GPU 将被跳过
    
    Returns:
        available_gpu_indices: 可用 GPU 的索引列表
        gpu_info: GPU 信息字典 {gpu_id: {"used": ..., "total": ..., "usage_ratio": ...}}
    """
    try:
        import pynvml
        pynvml.nvmlInit()
        use_pynvml = True
    except ImportError:
        # 如果没有 pynvml，回退到 torch.cuda（只能看到当前进程的显存）
        use_pynvml = False
        if not torch.cuda.is_available():
            return [], {}
    except Exception as e:
        # pynvml 初始化失败，回退到 torch.cuda
        use_pynvml = False
        if not torch.cuda.is_available():
            return [], {}
    
    available_gpu_indices = []
    gpu_info = {}
    
    if use_pynvml:
        # 使用 pynvml 获取真实的 GPU 显存使用情况
        num_gpus = pynvml.nvmlDeviceGetCount()
        for gpu_id in range(num_gpus):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                
                total_memory = mem_info.total / (1024**3)  # GB
                used_memory = mem_info.used / (1024**3)  # GB
                free_memory = mem_info.free / (1024**3)  # GB
                usage_ratio = used_memory / total_memory if total_memory > 0 else 0.0
                
                gpu_info[gpu_id] = {
                    "used": used_memory,
                    "total": total_memory,
                    "free": free_memory,
                    "usage_ratio": usage_ratio
                }
                
                # 如果显存使用率低于阈值，则可用
                if usage_ratio < threshold:
                    available_gpu_indices.append(gpu_id)
            except Exception as e:
                print(f"   [yellow]⚠️ Failed to check GPU {gpu_id} with pynvml: {e}[/yellow]")
                continue
    else:
        # 回退到 torch.cuda（只能看到当前进程的显存）
        num_gpus = torch.cuda.device_count()
        for gpu_id in range(num_gpus):
            try:
                total_memory = torch.cuda.get_device_properties(gpu_id).total_memory / (1024**3)  # GB
                allocated_memory = torch.cuda.memory_allocated(gpu_id) / (1024**3)  # GB
                reserved_memory = torch.cuda.memory_reserved(gpu_id) / (1024**3)  # GB
                
                # 使用 reserved_memory 作为当前进程的使用量
                used_memory = reserved_memory
                usage_ratio = used_memory / total_memory if total_memory > 0 else 0.0
                
                gpu_info[gpu_id] = {
                    "used": used_memory,
                    "total": total_memory,
                    "usage_ratio": usage_ratio,
                    "allocated": allocated_memory,
                    "reserved": reserved_memory,
                    "note": "Current process only"
                }
                
                # 如果显存使用率低于阈值，则可用
                if usage_ratio < threshold:
                    available_gpu_indices.append(gpu_id)
            except Exception as e:
                print(f"   [yellow]⚠️ Failed to check GPU {gpu_id}: {e}[/yellow]")
                continue
    
    return available_gpu_indices, gpu_info


def main():
    args = parse_args()
    console = Console()

    # 根据 input_channels 和 data_type 设置默认目录
    DEFAULT_DIRS = {
        ("normal", 1): {
            "input": "/mnt/huawei_deepcad/onepb/shards_task",
            "output": "/mnt/huawei_deepcad/siglip2_features"
        },
        ("normal", 3): {
            "input": "/mnt/huawei_deepcad/onepb/shards_task_3ch",
            "output": "/mnt/huawei_deepcad/siglip2_features_3ch"
        },
        ("slfm", 1): {
            "input": "/mnt/huawei_deepcad/onepb/shards_task_slfm",
            "output": "/mnt/huawei_deepcad/siglip2_features_slfm"
        },
        ("slfm", 3): {
            "input": "/mnt/huawei_deepcad/onepb/shards_task_slfm",
            "output": "/mnt/huawei_deepcad/siglip2_features_slfm"
        }
    }
    
    # 应用默认值
    dir_key = (args.data_type, args.input_channels)
    if args.input_dir is None:
        args.input_dir = DEFAULT_DIRS[dir_key]["input"]
    if args.output_dir is None:
        args.output_dir = DEFAULT_DIRS[dir_key]["output"]

    console.print("[bold cyan]" + "=" * 60 + "[/bold cyan]")
    console.print("[bold cyan]  SigLIP2 Distributed Feature Extraction[/bold cyan]")
    console.print("[bold cyan]" + "=" * 60 + "[/bold cyan]")
    console.print(f"[bold yellow]  Data Type: {args.data_type.upper()}[/bold yellow]")
    console.print(f"[bold yellow]  Input Channels: {args.input_channels} ({'Grayscale' if args.input_channels == 1 else 'RGB'})[/bold yellow]")
    console.print(f"[bold yellow]  Input Dir: {args.input_dir}[/bold yellow]")
    console.print(f"[bold yellow]  Output Dir: {args.output_dir}[/bold yellow]")
    if args.data_type == 'slfm':
        console.print(f"[bold magenta]  ⚠️  SLFM/2P Mode: Reading multi-frame stacks by frame index[/bold magenta]")

    # HuggingFace 模型已通过共享目录预下载（见 /mnt/huawei_deepcad/weights/...），此处不再配置镜像/缓存下发。

    # 0.5. 检查 GPU 显存使用情况（在 Ray 初始化之前）
    console.print(f"\n[bold green]🔍 Checking GPU Memory Usage...[/bold green]")
    console.print(f"   Memory threshold: {args.gpu_memory_threshold*100:.1f}%")
    
    available_gpu_indices, gpu_info = check_gpu_memory_usage(args.gpu_memory_threshold)
    
    # 显示所有 GPU 的显存使用情况
    for gpu_id, info in sorted(gpu_info.items()):
        status = "✅ Available" if gpu_id in available_gpu_indices else "❌ Skipped (over threshold)"
        console.print(f"   GPU {gpu_id}: {info['used']:.1f}GB / {info['total']:.1f}GB "
                     f"({info['usage_ratio']*100:.1f}%) - {status}")
    
    if not available_gpu_indices:
        console.print("[bold red]❌ No GPUs available after memory check! All GPUs exceed the threshold.[/bold red]")
        console.print("[yellow]💡 Tip: Try lowering --gpu_memory_threshold or free up GPU memory.[/yellow]")
        return
    
    # 设置 CUDA_VISIBLE_DEVICES 来限制 Ray 可见的 GPU
    # 注意：这需要在 Ray 初始化之前设置
    if available_gpu_indices != list(range(len(gpu_info))):
        # 只使用显存充足的 GPU
        cuda_visible_devices = ",".join(map(str, available_gpu_indices))
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        console.print(f"\n   [yellow]⚠️ Setting CUDA_VISIBLE_DEVICES={cuda_visible_devices} to limit GPU access[/yellow]")
        console.print(f"   [bold green]Available GPUs: {len(available_gpu_indices)}[/bold green] "
                     f"(out of {len(gpu_info)} total)")
    else:
        # 所有 GPU 都可用，清除可能存在的限制
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            del os.environ["CUDA_VISIBLE_DEVICES"]
        console.print(f"\n   [bold green]All {len(available_gpu_indices)} GPUs are available[/bold green]")

    # 1. 初始化 Ray
    runtime_env = {
        "working_dir": current_dir,
        "env_vars": {
            "PYTHONPATH": f"{current_dir}:{SSL_PATH}:{os.getenv('PYTHONPATH', '')}",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        "excludes": ["*.pth", "*.npy", "output/", ".git/", "__pycache__/"]
    }
    
    # 如果设置了 CUDA_VISIBLE_DEVICES，也传递给 Ray runtime_env
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        runtime_env["env_vars"]["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]

    console.print(f"\n[bold green]📡 Initializing Ray Cluster...[/bold green]")
    ray.init(address=args.ray_address, runtime_env=runtime_env, ignore_reinit_error=True)
    
    resources = ray.cluster_resources()
    num_gpus = int(resources.get("GPU", 0))
    available_cpus = int(resources.get("CPU", 0))
    
    console.print(f"   Cluster Resources: {resources}")
    console.print(f"   Detected [bold blue]{num_gpus} GPUs[/bold blue] (after filtering)")
    console.print(f"   Detected [bold blue]{available_cpus} CPUs[/bold blue]")

    if num_gpus <= 0:
        console.print("[bold red]❌ No GPUs available. Exiting.[/bold red]")
        return
    
    # 更新可用 GPU 数量（Ray 看到的 GPU 数量）
    num_available_gpus = num_gpus

    # 2. 扫描任务 & 断点续传过滤
    console.print(f"\n[bold green]📂 Scanning input directory...[/bold green]")
    console.print(f"   Input: {args.input_dir}")
    
    all_json_files = glob.glob(os.path.join(args.input_dir, "**/*.json"), recursive=True)
    
    if not all_json_files:
        console.print("[red]❌ No JSON files found![/red]")
        return

    console.print(f"   Found {len(all_json_files)} JSON files")
    console.print(f"\n[bold green]🔍 Checking existing outputs...[/bold green]")
    console.print(f"   Output: {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    tasks_to_run = []
    skipped_count = 0
    
    # 预先获取输出目录下的所有文件名
    existing_files = set(os.listdir(args.output_dir))

    for f in all_json_files:
        target_name = get_output_filename(f)
        if target_name in existing_files:
            skipped_count += 1
        else:
            tasks_to_run.append(f)

    console.print(f"   Total Shards: {len(all_json_files)}")
    console.print(f"   Skipped: [yellow]{skipped_count}[/yellow] (Already processed)")
    console.print(f"   Remaining: [bold green]{len(tasks_to_run)}[/bold green]")

    if not tasks_to_run:
        console.print("\n[bold green]✅ All tasks completed! Nothing to do.[/bold green]")
        return

    # 3. 启动 Actors
    console.print(f"\n[bold green]🚀 Launching Actors...[/bold green]")
    
    # 导入 Actor
    if args.use_prefetch:
        from actors import SigLIP2ActorPrefetch as ActorClass
        console.print("   Using: SigLIP2ActorPrefetch (IO prefetch enabled)")
    else:
        from actors import SigLIP2Actor as ActorClass
        console.print("   Using: SigLIP2Actor")
    
    # 计算 Actor 数量
    # 如果指定了 --num_gpus，使用指定值；否则使用所有可用 GPU（已通过显存检测）
    if args.num_gpus is not None:
        if args.num_gpus <= 0:
            console.print("[bold red]❌ --num_gpus must be > 0[/bold red]")
            return
        if args.num_gpus > num_available_gpus:
            console.print(f"   [yellow]⚠️ Requested {args.num_gpus} GPUs, but only {num_available_gpus} available (after memory check). Using {num_available_gpus}.[/yellow]")
            desired_actor_count = num_available_gpus
        else:
            desired_actor_count = args.num_gpus
            console.print(f"   Using [bold blue]{desired_actor_count}[/bold blue] GPUs (out of {num_available_gpus} available)")
    else:
        desired_actor_count = num_available_gpus
        console.print(f"   Using all [bold blue]{num_available_gpus}[/bold blue] available GPUs")
    
    num_cpus_per_actor = args.cpus_per_actor
    
    # 检查 CPU 约束
    max_actors_by_cpu = available_cpus // num_cpus_per_actor
    if max_actors_by_cpu < desired_actor_count:
        console.print(f"   [yellow]CPU constrained: {desired_actor_count} -> {max_actors_by_cpu} actors[/yellow]")
        desired_actor_count = max_actors_by_cpu
    
    if desired_actor_count <= 0:
        console.print("[bold red]❌ Cannot launch any actors. Check CPU resources.[/bold red]")
        return
    
    console.print(f"   Initializing {desired_actor_count} Actors (each {num_cpus_per_actor} CPUs, 1 GPU)")

    # 批量创建 Actor handle
    # 注意：Ray 集群场景下，raylet 并不知道哪些 GPU 被“外部进程”占用。
    # 我们在 Actor 侧做了 fail-fast（gpu_memory_threshold），因此这里需要“创建失败就重试”，
    # 直到拿到足够的 healthy actors 或达到最大尝试次数。
    max_attempts = max(1, int(desired_actor_count * float(args.actor_startup_max_factor)))
    actor_handles = []
    total_created = 0

    def _new_actor():
        return ActorClass.options(num_cpus=num_cpus_per_actor).remote(
            batch_size=args.batch_size,
            gpu_memory_threshold=args.gpu_memory_threshold,
            num_workers=num_cpus_per_actor,  # 将 CPU 核数透传给 Actor 内部的 IO 线程池
        )

    while len(actor_handles) < desired_actor_count and total_created < max_attempts:
        actor_handles.append(_new_actor())
        total_created += 1
    
    # 健康检查 - 短超时，快速失败
    console.print("   Performing health check (timeout=300s)...")
    healthy_actors = []
    ping_refs = [actor.ping.remote() for actor in actor_handles]
    
    try:
        start_time = time.time()
        # 使用短超时，不要阻塞太久
        ready, not_ready = ray.wait(ping_refs, num_returns=len(ping_refs), timeout=300)
        
        ref_to_actor = {ref: actor for ref, actor in zip(ping_refs, actor_handles)}
        failed_count = 0
        
        for ref in ready:
            try:
                ray.get(ref)
                healthy_actors.append(ref_to_actor[ref])
            except Exception as e:
                failed_count += 1
                if failed_count <= 3:  # 只打印前 3 个失败
                    short_msg = str(e)[:150]
                    console.print(f"   [dim yellow]⚠️ Actor failed: {short_msg}[/dim yellow]")
        
        if failed_count > 3:
            console.print(f"   [yellow]⚠️ ... and {failed_count - 3} more actors failed[/yellow]")
        
        # 如果超时的 Actor 存在，也统计一下
        if not_ready:
            console.print(f"   [yellow]⚠️ {len(not_ready)} actors timed out during init[/yellow]")
        
        # ========== 简化的重试逻辑 ==========
        # 只重试一轮，不要无限循环
        if len(healthy_actors) < desired_actor_count and total_created < max_attempts:
            need = min(desired_actor_count - len(healthy_actors), max_attempts - total_created, 4)
            if need > 0:
                console.print(f"   [yellow]Retrying: creating {need} more actors...[/yellow]")
                
                new_actors = [_new_actor() for _ in range(need)]
                total_created += need
                
                new_ping_refs = [actor.ping.remote() for actor in new_actors]
                ready2, _ = ray.wait(new_ping_refs, num_returns=len(new_ping_refs), timeout=30)
                ref_to_actor2 = {ref: actor for ref, actor in zip(new_ping_refs, new_actors)}
                
                retry_success = 0
                for ref in ready2:
                    try:
                        ray.get(ref)
                        healthy_actors.append(ref_to_actor2[ref])
                        retry_success += 1
                    except:
                        pass
                
                if retry_success > 0:
                    console.print(f"   [green]✓ Retry succeeded: {retry_success} more actors[/green]")
                else:
                    console.print(f"   [yellow]⚠️ Retry failed, proceeding with {len(healthy_actors)} actors[/yellow]")
        
        # 限制每节点最大 Actor 数
        if args.max_actors_per_node < num_gpus:
            console.print(f"   Checking node distribution...")
            
            node_info_refs = [actor.get_node_info.remote() for actor in healthy_actors]
            node_infos = []
            
            for i, info_ref in enumerate(node_info_refs):
                try:
                    info = ray.get(info_ref, timeout=10)
                    node_infos.append((i, info))
                except Exception as e:
                    node_infos.append((i, {"hostname": "unknown", "is_a100": False, "gpu_total_mem_gb": 0}))
            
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
                    console.print(f"   [yellow]{hostname}: {len(actor_indices)} -> {args.max_actors_per_node} actors[/yellow]")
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
        
        console.print(f"   Healthy Actors: [bold green]{len(healthy_actors)}[/bold green] / {desired_actor_count}")
        
        if not_ready:
            console.print(f"   [yellow]⚠️ {len(not_ready)} actors timed out[/yellow]")

    except Exception as e:
        console.print(f"[red]❌ Critical error during actor init: {e}[/red]")
        return

    if not healthy_actors:
        console.print("[bold red]❌ No healthy actors available! Exiting.[/bold red]")
        return

    # --- 关键步骤：建立 Actor 到 Hostname 的映射 ---
    console.print("   Registering actor locations...")
    actor_to_hostname = {}
    valid_actors = []
    
    # 并行获取所有 actor 的 hostname
    hostname_refs = [actor.get_node_info.remote() for actor in healthy_actors]
    
    # 带超时的等待
    ready_refs, _ = ray.wait(hostname_refs, num_returns=len(healthy_actors), timeout=30)
    
    for actor, ref in zip(healthy_actors, hostname_refs):
        if ref in ready_refs:
            try:
                info = ray.get(ref)
                hostname = info['hostname']
                actor_to_hostname[actor] = hostname
                valid_actors.append(actor)
            except Exception as e:
                console.print(f"   [yellow]⚠️ Failed to get hostname for actor: {e}[/yellow]")
    
    if not valid_actors:
        console.print("[red]❌ No valid actors with hostname info![/red]")
        return
    
    console.print(f"   Active Actors: {len(valid_actors)}")

    # 4. 执行自定义调度循环 (Bad Node Isolation)
    console.print(f"\n[bold green]⚡ Processing {len(tasks_to_run)} shards with Node Isolation...[/bold green]")

    # 状态变量
    idle_actors = list(valid_actors)  # 空闲 Actor 队列
    pending_tasks = list(tasks_to_run)  # 待处理任务队列
    running_futures = {}  # {ObjectRef: (actor, shard_path)}
    
    bad_nodes = set()     # 黑名单集合
    failed_shards = []    # 失败的任务
    
    success_count = 0
    total_images = 0
    
    # 进度条
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("{task.completed}/{task.total}"),
        TextColumn("[red]Bad Nodes: {task.fields[bad_nodes]}[/red]"),
        TimeRemainingColumn(),
        console=console
    ) as progress:
        
        task_id = progress.add_task("Processing", total=len(tasks_to_run), bad_nodes=0)
        
        try:
            while pending_tasks or running_futures:
                # --- 1. 任务派发 (Submission) ---
                # 只要有空闲 actor 且有待办任务，就派发
                while idle_actors and pending_tasks:
                    actor = idle_actors.pop()  # 取出一个空闲 actor
                    hostname = actor_to_hostname.get(actor, "unknown")
                    
                    # [核心逻辑] 检查节点黑名单
                    if hostname in bad_nodes:
                        # 如果这个 actor 在坏节点上，直接丢弃，不给任务
                        # 也不把它放回 idle_actors，相当于"杀掉"了这个 actor
                        continue
                
                    # 取出一个任务
                    shard_path = pending_tasks.pop()
                    
                    # 提交任务
                    if args.use_prefetch:
                        future = actor.extract_shard_prefetch.remote(shard_path, args.output_dir, args.ar_strategy)
                    else:
                        future = actor.extract_shard.remote(shard_path, args.output_dir, args.ar_strategy)
                    
                    running_futures[future] = (actor, shard_path)

                # 如果没有正在跑的任务了（且 tasks 也没分发出去，说明 idle_actors 耗尽或全在坏节点），退出
                if not running_futures and not pending_tasks:
                    break

                # --- 2. 等待结果 (Wait) ---
                # 每次只等 1 个完成，保持循环快速流动
                if running_futures:
                    done_refs, _ = ray.wait(list(running_futures.keys()), num_returns=1, timeout=1.0)
                else:
                    done_refs = []
                
                # --- 3. 处理结果 (Process) ---
                for ref in done_refs:
                    actor, shard_path = running_futures.pop(ref)
                    hostname = actor_to_hostname.get(actor, "unknown")

                    try:
                        result = ray.get(ref)
                        # result 格式: {"status": "...", "hostname": "...", "count": ...}
                        status = result.get("status", "ERROR")

                        if status == "FATAL_MOUNT_ERROR":
                            # [核心逻辑] 发现坏节点
                            console.print(f"   [bold red]🚫 Node {hostname} marked as BAD. Isolating...[/bold red]")
                            bad_nodes.add(hostname)
                            progress.update(task_id, bad_nodes=len(bad_nodes))
                            failed_shards.append((shard_path, "BAD_NODE"))
                            # 不把 actor 放回 idle_actors，相当于丢弃该 actor

                        elif status == "SUCCESS":
                            success_count += 1
                            total_images += result.get("count", 0)
                            idle_actors.append(actor)

                        else:
                            # 其他普通错误：节点没坏，把 actor 放回去继续干活
                            idle_actors.append(actor)
                            failed_shards.append((shard_path, status))

                    except Exception as e:
                        console.print(f"   [red]Task crash: {e}[/red]")
                        # 发生未知崩溃，保险起见不复用该 actor
                        failed_shards.append((shard_path, "CRASH"))

                    progress.advance(task_id)
                     
        except KeyboardInterrupt:
            console.print("[yellow]Interrupted by user. Exiting...[/yellow]")
            raise
        except Exception as e:
            console.print(f"[red]Unexpected error: {e}[/red]")
            import traceback
            traceback.print_exc()

    # 5. 总结与日志
    console.print("\n" + "=" * 60)
    console.print("[bold green]✅ Processing Complete![/bold green]")
    console.print(f"   Successful shards: {success_count}")
    console.print(f"   Failed shards: {len(failed_shards)}")
    console.print(f"   Bad Nodes Detected: {len(bad_nodes)}")
    if bad_nodes:
        console.print(f"   [red]Blacklisted: {list(bad_nodes)}[/red]")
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

