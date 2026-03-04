"""
任务调度模块
负责 Ray Actor 的创建和任务分发
"""
import ray
from typing import List, Dict, Any
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeRemainingColumn
from rich.console import Console


def create_actors(num_actors: int, cpus_per_actor: int, batch_size: int, console: Console) -> List:
    """创建 Ray Actors"""
    from actors import SigLIP2Actor
    
    console.print(f"   Launching {num_actors} Actors (each {cpus_per_actor} CPUs, 1 GPU)")
    
    actors = [
        SigLIP2Actor.options(num_cpus=cpus_per_actor, num_gpus=1).remote(
            batch_size=batch_size,
            num_workers=cpus_per_actor,
        )
        for _ in range(num_actors)
    ]
    
    console.print(f"   [bold green]{num_actors} Actors ready[/bold green]")
    return actors


def run_tasks(actors: List, tasks: List[str], output_dir: str, ar_strategy: str, console: Console):
    """
    执行任务调度
    
    Returns:
        (success_count, failed_shards, total_images)
    """
    idle_actors = list(actors)
    pending_tasks = list(tasks)
    running_futures = {}  # {ObjectRef: (actor, shard_path)}
    
    failed_shards = []
    success_count = 0
    total_images = 0
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("{task.completed}/{task.total}"),
        TimeRemainingColumn(),
        console=console
    ) as progress:
        
        task_id = progress.add_task("Processing", total=len(tasks))
        
        try:
            while pending_tasks or running_futures:
                # 派发任务
                while idle_actors and pending_tasks:
                    actor = idle_actors.pop()
                    shard_path = pending_tasks.pop()
                    future = actor.extract_shard.remote(shard_path, output_dir, ar_strategy)
                    running_futures[future] = (actor, shard_path)

                if not running_futures:
                    break

                # 等待任务完成
                done_refs, _ = ray.wait(list(running_futures.keys()), num_returns=1, timeout=1.0)
                
                for ref in done_refs:
                    actor, shard_path = running_futures.pop(ref)

                    try:
                        result = ray.get(ref)
                        status = result.get("status", "ERROR")

                        if status == "SUCCESS":
                            success_count += 1
                            total_images += result.get("count", 0)
                        else:
                            failed_shards.append((shard_path, status))
                        
                        # 无论成功失败，actor 都可复用
                        idle_actors.append(actor)
                        progress.advance(task_id)

                    except Exception as e:
                        console.print(f"   [red]Task error: {e}[/red]")
                        failed_shards.append((shard_path, "CRASH"))
                        idle_actors.append(actor)
                        progress.advance(task_id)
                     
        except KeyboardInterrupt:
            console.print("[yellow]Interrupted by user. Exiting...[/yellow]")
            raise
    
    return success_count, failed_shards, total_images

