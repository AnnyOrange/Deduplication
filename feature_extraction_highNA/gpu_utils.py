"""
GPU 工具函数
负责 GPU 初始化、忙卡检测等
"""
import os
import socket
import subprocess
import torch

try:
    import ray
except ImportError:
    ray = None


def init_gpu():
    """
    初始化 GPU，返回 (device, ray_gpu_ids, hostname)
    """
    hostname = socket.gethostname()
    
    if torch.cuda.is_available():
        try:
            gpu_ids = ray.get_gpu_ids() if ray else []
        except Exception:
            gpu_ids = []
        
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
        return device, gpu_ids, hostname
    else:
        return torch.device("cpu"), [], hostname


def check_gpu_busy(threshold: float, ray_gpu_ids: list, hostname: str):
    """
    检查 GPU 是否繁忙，超过阈值则抛出异常
    
    Args:
        threshold: 显存使用率阈值 (0.0-1.0)
        ray_gpu_ids: Ray 分配的 GPU IDs
        hostname: 主机名
    """
    if threshold <= 0.0 or threshold > 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    phys_gpu_id = int(cvd.split(",")[0]) if cvd else 0
    
    used_gb, total_gb, usage_ratio = _get_gpu_memory(phys_gpu_id, ray_gpu_ids)
    
    if usage_ratio >= threshold:
        raise RuntimeError(
            f"GPU busy: {hostname}:GPU{phys_gpu_id} "
            f"({used_gb:.1f}/{total_gb:.1f}GB, {usage_ratio*100:.0f}%) >= {threshold*100:.0f}%"
        )
    
    print(f"[GPU_OK] {hostname}:GPU{phys_gpu_id} ({used_gb:.1f}/{total_gb:.1f}GB, {usage_ratio*100:.0f}%)")


def check_gpu_memory(min_free_gb: float = 8.0):
    """检查 GPU 可用显存是否足够"""
    if not torch.cuda.is_available():
        return
    
    torch.cuda.empty_cache()
    free_mem, total_mem = torch.cuda.mem_get_info()
    free_gb = free_mem / (1024**3)
    total_gb = total_mem / (1024**3)
    
    print(f"   GPU Memory: {free_gb:.2f}GB free / {total_gb:.2f}GB total")
    
    if free_gb < min_free_gb:
        raise RuntimeError(f"Insufficient GPU memory. Need {min_free_gb}GB, found {free_gb:.2f}GB.")


def _get_gpu_memory(phys_gpu_id: int, ray_gpu_ids: list):
    """获取 GPU 显存使用情况，返回 (used_gb, total_gb, usage_ratio)"""
    try:
        import pynvml
        pynvml.nvmlInit()
        if phys_gpu_id is None and ray_gpu_ids:
            phys_gpu_id = int(ray_gpu_ids[0])
        handle = pynvml.nvmlDeviceGetHandleByIndex(phys_gpu_id or 0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total_gb = mem.total / (1024**3)
        used_gb = mem.used / (1024**3)
    except Exception:
        # 退化到 nvidia-smi
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={phys_gpu_id}", 
             "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.STDOUT, text=True, timeout=5
        ).strip()
        line = out.splitlines()[0]
        used_mib, total_mib = [float(x.strip()) for x in line.split(",")]
        used_gb = used_mib / 1024.0
        total_gb = total_mib / 1024.0
    
    usage_ratio = used_gb / total_gb if total_gb else 0.0
    return used_gb, total_gb, usage_ratio

