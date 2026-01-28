"""
SigLIP2 Ray Actor 实现
IO 优先设计：使用多线程并行加载图像，最大化 GPU 利用率
"""
import ray
import torch
import numpy as np
import os
import json
import gc
import socket
import time
import random
import subprocess
from typing import List, Dict, Any, Optional, Tuple
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from threading import Thread

# 启用 PyTorch 显存碎片整理优化
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


class SigLIP2Engine:
    """
    SigLIP2 特征提取引擎（普通基类，非 Ray Actor）
    包含所有核心逻辑，可以被 Ray Actor 类继承
    
    设计原则:
    1. IO 优先: 使用多线程预加载图像，避免 GPU 空闲
    2. 批处理: 动态调整 batch size 以最大化吞吐量
    3. 容错: 单图失败不影响整体处理
    """
    
    def __init__(self, batch_size: int = 32, gpu_memory_threshold: Optional[float] = None, num_workers: int = 8):
        """
        Args:
            batch_size: 推理时的 batch size
            gpu_memory_threshold: 若不为 None，则在 actor 启动时检查分配到的 GPU 显存占用率，
                                 超过阈值直接 fail-fast（用于避开被其他任务占用的"忙卡"）。
            num_workers: IO 线程数，控制并行加载图像的线程数量
        """
        # Ray 会通过 CUDA_VISIBLE_DEVICES 隔离/分配 GPU；这里显式绑定到 Ray 分配的那张卡，
        # 避免在少数环境下默认落到错误的 cuda:0。
        if torch.cuda.is_available():
            try:
                gpu_ids = ray.get_gpu_ids()  # e.g. [0.0] (logical ids)
            except Exception:
                gpu_ids = []

            # 在 Ray 设置了 CUDA_VISIBLE_DEVICES 的情况下，actor 进程通常只“看见”1 张卡，
            # 因此直接使用 cuda:0 即可（对应那张可见卡）。
            torch.cuda.set_device(0)
            self.device = torch.device("cuda:0")
            self.ray_gpu_ids = gpu_ids
        else:
            self.device = torch.device("cpu")
            self.ray_gpu_ids = []
        self.hostname = socket.gethostname()
        # 简化初始化日志，避免刷屏
        # print(f"🚀 Initializing SigLIP2Actor on {self.device} (Host: {self.hostname}, Ray GPU IDs: {self.ray_gpu_ids})")

        # ===== Fail-fast: 避开“忙卡”（被其他进程占用显存过高）=====
        # 注意：Ray 集群通常在 ray start 时就登记了 GPU 资源，driver 侧的 CUDA_VISIBLE_DEVICES 不一定能限制调度。
        # 因此这里在 actor 进程内，对 Ray 分配的那张 GPU 做一次全局显存占用率检查，超阈值则直接让 actor init 失败，
        # 由上层重试创建，直到调度到“空闲卡”。
        if torch.cuda.is_available() and gpu_memory_threshold is not None:
            try:
                threshold = float(gpu_memory_threshold)
                if threshold <= 0.0 or threshold > 1.0:
                    raise ValueError(f"gpu_memory_threshold must be in (0, 1], got {threshold}")

                # Ray 会把该进程的 CUDA_VISIBLE_DEVICES 设置为一个或多个“物理 GPU id”
                # num_gpus=1 时通常是单个 id。
                cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
                phys_gpu_id = None
                if cvd:
                    # 取第一个可见设备作为“被分配的物理 GPU”
                    try:
                        phys_gpu_id = int(cvd.split(",")[0])
                    except Exception:
                        phys_gpu_id = None

                usage_ratio = None
                used_gb = None
                total_gb = None

                # 1) 优先用 pynvml（如果可用）
                try:
                    import pynvml  # type: ignore

                    pynvml.nvmlInit()
                    if phys_gpu_id is None:
                        # 兜底：用 Ray gpu ids（通常就是物理 index）
                        if self.ray_gpu_ids:
                            phys_gpu_id = int(self.ray_gpu_ids[0])
                    if phys_gpu_id is None:
                        phys_gpu_id = 0

                    handle = pynvml.nvmlDeviceGetHandleByIndex(phys_gpu_id)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    total_gb = mem.total / (1024**3)
                    used_gb = mem.used / (1024**3)
                    usage_ratio = used_gb / total_gb if total_gb else 0.0
                except Exception:
                    # 2) 退化到 nvidia-smi（通常集群都有）
                    # 输出示例： "71461, 81920" (MiB)
                    if phys_gpu_id is None:
                        if self.ray_gpu_ids:
                            phys_gpu_id = int(self.ray_gpu_ids[0])
                        else:
                            phys_gpu_id = 0
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            f"--id={phys_gpu_id}",
                            "--query-gpu=memory.used,memory.total",
                            "--format=csv,noheader,nounits",
                        ],
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=5,
                    ).strip()
                    # 可能有多行，只取第一行
                    line = out.splitlines()[0]
                    used_mib_str, total_mib_str = [x.strip() for x in line.split(",")]
                    used_mib = float(used_mib_str)
                    total_mib = float(total_mib_str)
                    used_gb = used_mib / 1024.0
                    total_gb = total_mib / 1024.0
                    usage_ratio = used_gb / total_gb if total_gb else 0.0

                if usage_ratio is not None and usage_ratio >= threshold:
                    msg = (
                        f"GPU busy on host={self.hostname}, phys_gpu_id={phys_gpu_id}, "
                        f"used={used_gb:.1f}GB / total={total_gb:.1f}GB ({usage_ratio*100:.1f}%) "
                        f">= threshold {threshold*100:.1f}%"
                    )
                    # 不再在这里打印，让异常消息携带信息即可
                    raise RuntimeError(msg)
                else:
                    if usage_ratio is not None:
                        # 成功时打印简短信息
                        print(
                            f"[GPU_OK] {self.hostname}:GPU{phys_gpu_id} "
                            f"({used_gb:.1f}/{total_gb:.1f}GB, {usage_ratio*100:.0f}%)"
                        )
            except Exception as e:
                # 让 actor init 失败（由上层创建逻辑重试）
                raise
        
        # GPU 显存检查
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            free_mem, total_mem = torch.cuda.mem_get_info()
            free_mem_gb = free_mem / (1024**3)
            total_mem_gb = total_mem / (1024**3)
            print(f"   GPU Memory: {free_mem_gb:.2f}GB free / {total_mem_gb:.2f}GB total")
            
            if free_mem_gb < 8.0:
                raise RuntimeError(f"Insufficient GPU memory. Need 8GB, found {free_mem_gb:.2f}GB.")
        
        # 加载模型
        try:
            from model import build_model
            
            self.model = build_model(
                name="siglip2",
                pool="mean"
            )
            
            # 使用 float16 推理以节省显存
            if torch.cuda.is_bf16_supported():
                print("   Using bfloat16")
                self.model.bfloat16()
                self.dtype = torch.bfloat16
            else:
                print("   Using float16")
                self.model.half()
                self.dtype = torch.float16
            
            self.model.to(self.device)
            self.model.eval()
            
            # 动态设定 Batch Size
            if torch.cuda.is_available():
                free_mem_after, _ = torch.cuda.mem_get_info()
                free_mem_gb = free_mem_after / (1024**3)
                
                # SigLIP2 384x384 估算: ~0.1GB per sample
                safe_mem = max(0.5, free_mem_gb - 2.0)
                self.batch_size = min(batch_size, int(safe_mem / 0.15))
                self.batch_size = max(4, self.batch_size)
                print(f"   Batch Size: {self.batch_size}")
            else:
                self.batch_size = 4
            
            # IO 配置 - 动态适配当前节点的 CPU 资源
            # 1. 获取当前节点的 CPU 核数
            total_cpus = os.cpu_count() or 8
            
            # 2. 获取当前节点的 GPU 数量（用于估算合理的 per-GPU 线程数）
            num_gpus_on_node = 2
            
            # 3. 计算合理上限：为每张 GPU 预留一定的 CPU 核数，避免超配
            #    预留 2 个核给系统和 Ray，其余平分给各 GPU
            available_cpus = max(1, total_cpus - 2)
            max_workers_per_gpu = max(4, available_cpus // num_gpus_on_node)
            
            # 4. 取用户指定值和合理上限的较小者
            self.io_workers = min(num_workers, max_workers_per_gpu)
            
            print(f"   IO Workers: {self.io_workers} "
                  f"(requested={num_workers}, node_cpus={total_cpus}, node_gpus={num_gpus_on_node}, "
                  f"max_per_gpu={max_workers_per_gpu})")
            
            print(f"✅ SigLIP2Actor initialized successfully")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            import traceback
            traceback.print_exc()
            raise e

    def ping(self) -> str:
        """健康检查"""
        return "pong"

    def get_node_info(self) -> Dict[str, Any]:
        """返回节点信息"""
        is_a100 = False
        total_mem_gb = 0
        if torch.cuda.is_available():
            _, total_mem = torch.cuda.mem_get_info()
            total_mem_gb = total_mem / (1024**3)
            is_a100 = total_mem_gb >= 38.0
        return {
            "hostname": self.hostname,
            "is_a100": is_a100,
            "gpu_total_mem_gb": total_mem_gb
        }

    def extract_shard(self, json_path: str, output_dir: str, ar_strategy: str = 'crop') -> Dict[str, Any]:
        """
        处理单个 JSON shard 文件
        
        Args:
            json_path: JSON 文件路径，包含图像列表
            output_dir: 输出目录
            ar_strategy: 长宽比处理策略 ('crop', 'warp', 'tile')
            
        Returns:
            {
                "shard_id": str,
                "count": int,
                "status": "SUCCESS" | "SKIP" | "ERROR_IO" | "FATAL_MOUNT_ERROR",
                "hostname": str,
                "error_msg": str
            }
        """
        from processor import ImageProcessor
        
        shard_name = os.path.splitext(os.path.basename(json_path))[0]
        shard_id = shard_name
        
        # 熔断阈值定义
        ABORT_THRESHOLD_RATIO = 0.8  # I/O 错误率超过 80% 时触发熔断
        MIN_ITEMS_FOR_ABORT = 100    # 至少处理 100 个文件才判断是否熔断
        
        # 错误计数器（本次 shard）- 区分文件不存在和真正的 I/O 错误
        file_not_found_count = 0  # 文件不存在（数据源问题）
        real_io_error_count = 0   # 真正的 I/O 错误（NFS 挂载问题）
        total_processed = 0
        
        # 兼容旧变量名（用于后续逻辑）
        io_error_count = 0  # 所有错误的总和
        
        try:
            # 检查文件是否存在
            if not os.path.exists(json_path):
                print(f"[ERR] JSON not found on {self.hostname}: {json_path}")
                return {
                    "shard_id": shard_id,
                    "count": 0,
                    "status": "ERROR_IO",
                    "hostname": self.hostname,
                    "error_msg": f"JSON file not found: {json_path}"
                }

            with open(json_path, 'r') as f:
                data = json.load(f)
            
            # 解析 JSON 结构
            global_meta = data.get('meta', {}) if isinstance(data, dict) else {}
            
            # 检查是否为 2P 数据（多帧堆叠数据，需要按帧索引读取）
            is_2p_shard = global_meta.get('is_2p', False)
            
            # 如果没有 type_label，根据 meta 中的 height 和 width 计算 AR 来判断
            if 'type_label' not in global_meta:
                h = global_meta.get('height', -1)
                w = global_meta.get('width', -1)
                if h > 0 and w > 0:
                    ar = w / h
                    # 判断是否为 huge（h 和 w 都大于 2048）
                    is_huge = h > 2048 and w > 2048
                    # 使用与 sharding.py 相同的 AR 阈值
                    if ar <= 0.8:
                        shape_label = 'portrait'
                    elif ar < 1.2:
                        shape_label = 'square'
                    else:
                        shape_label = 'landscape'
                    
                    # 组合 type_label
                    if is_huge:
                        global_type_label = f'huge_{shape_label}'
                    else:
                        global_type_label = f'standard_{shape_label}' if shape_label != 'square' else 'standard_small_square'
                else:
                    global_type_label = 'standard_small_square'  # 默认值
            else:
                global_type_label = global_meta.get('type_label', 'standard_small_square')
            
            # 提取文件列表
            items = self._extract_items(data)
            
            if not items:
                print(f"[WARN] No items found in {shard_id}")
                return {
                    "shard_id": shard_id,
                    "count": 0,
                    "status": "SKIP",
                    "hostname": self.hostname,
                    "error_msg": "No items found in shard"
                }

            processor = ImageProcessor(ar_strategy=ar_strategy)
            
            # ============== IO 优先处理 ==============
            feature_list = []
            valid_paths = []
            
            # 使用生产者-消费者模式
            # 生产者：多线程加载图像
            # 消费者：GPU 批量推理
            
            with torch.no_grad():
                current_batch_tensors = []
                current_batch_paths = []
                
                # 多线程加载
                def load_and_process(item):
                    nonlocal io_error_count, file_not_found_count, real_io_error_count, total_processed
                    
                    if isinstance(item, str):
                        path = item
                        type_label = global_type_label
                        frame_idx = None  # 普通模式
                    else:
                        path = item.get('path') or item.get('image_path')
                        item_meta = item.get('meta', {})
                        type_label = item_meta.get('type_label') or item.get('type_label') or global_type_label
                        # 2P 模式：获取帧索引
                        frame_idx = item.get('frame_idx') if is_2p_shard else None
                    
                    total_processed += 1
                    
                    if not path:
                        file_not_found_count += 1
                        io_error_count += 1
                        return None
                    
                    # 检查文件是否存在（I/O 操作）
                    try:
                        if not os.path.exists(path):
                            # 文件不存在 - 这是数据源问题，不是 NFS 问题
                            file_not_found_count += 1
                            io_error_count += 1
                            return None
                    except (OSError, IOError) as e:
                        # 真正的 I/O 错误（如 NFS 挂载问题）
                        real_io_error_count += 1
                        io_error_count += 1
                        if random.random() < 0.01:
                            print(f"[WARN] I/O error checking path: {path} - {e}")
                        return None
                    
                    try:
                        # 2P 模式传入 frame_idx，普通模式为 None
                        processed = processor.process(path, type_label, frame_idx=frame_idx)
                        # 返回时包含 frame_idx 以便后续构建唯一标识
                        if frame_idx is not None:
                            return (f"{path}#frame{frame_idx}", processed, type_label)
                        else:
                        return (path, processed, type_label)
                    except (OSError, IOError) as e:
                        # 真正的 I/O 错误（如读取文件失败）
                        real_io_error_count += 1
                        io_error_count += 1
                        if random.random() < 0.01:
                            print(f"[WARN] I/O error processing: {path} (frame_idx={frame_idx}) - {e}")
                        return None
                    except FileNotFoundError:
                        # 文件不存在
                        file_not_found_count += 1
                        io_error_count += 1
                        return None
                    except Exception as e:
                        # 其他错误（非 I/O）
                        if random.random() < 0.01:
                            print(f"[WARN] Process failed: {path} (frame_idx={frame_idx}) - {e}")
                        return None
                
                with ThreadPoolExecutor(max_workers=self.io_workers) as executor:
                    # 使用 as_completed 实现流式处理，避免等待所有结果
                    # 同时收集结果
                    futures = {executor.submit(load_and_process, item): item for item in items}
                    results = []
                    for future in as_completed(futures):
                        results.append(future.result())
                
                # --- 核心修改点：检查熔断 ---
                # 只根据"真正的 I/O 错误"来判断是否是 NFS 问题
                # "文件不存在"不算 NFS 问题，可能只是数据源有缺失
                if total_processed >= MIN_ITEMS_FOR_ABORT:
                    real_io_ratio = real_io_error_count / total_processed
                    total_error_ratio = io_error_count / total_processed
                    
                    # 只有"真正的 I/O 错误"比例高时才认为是 NFS 问题
                    if real_io_ratio >= 0.5:  # 50% 以上是真正的 I/O 错误
                        print(f"[ABORT] Shard {shard_id} aborted on {self.hostname}. "
                              f"Bad mount detected: {real_io_error_count}/{total_processed} real I/O errors ({real_io_ratio:.1%})")
                        return {
                            "shard_id": shard_id,
                            "count": 0,
                            "status": "FATAL_MOUNT_ERROR",  # <--- 这个状态码通知主程序拉黑节点
                            "hostname": self.hostname,
                            "error_msg": f"High real I/O error rate ({real_io_error_count}/{total_processed} = {real_io_ratio:.1%})"
                        }
                    elif total_error_ratio >= ABORT_THRESHOLD_RATIO and file_not_found_count > 0:
                        # 如果大部分是"文件不存在"，只是警告，不拉黑节点
                        print(f"[WARN] Shard {shard_id} on {self.hostname}: "
                              f"{file_not_found_count} files not found, {real_io_error_count} I/O errors. "
                              f"Data source issue, NOT NFS problem.")
                
                # 处理加载结果
                for res in results:
                    if res is None:
                        continue
                    
                    path, processed, type_label = res
                    
                    if isinstance(processed, list):
                        # Huge Image: 先 flush 当前 batch，然后处理 patches
                        if current_batch_tensors:
                            self._flush_batch(
                                current_batch_tensors, current_batch_paths,
                                feature_list, valid_paths
                            )
                            current_batch_tensors = []
                            current_batch_paths = []
                        
                        # 处理 huge image patches
                        try:
                            patches = torch.cat(processed, dim=0).to(self.device, dtype=self.dtype)
                            patch_feats = []
                            
                            for i in range(0, patches.shape[0], self.batch_size):
                                batch_patches = patches[i:i+self.batch_size]
                                batch_out = self.model(batch_patches)
                                patch_feats.append(batch_out)
                            
                            if patch_feats:
                                feats = torch.cat(patch_feats, dim=0)
                                # 所有 patches 的特征取平均
                                img_feat = feats.mean(dim=0, keepdim=True)
                                feature_list.append(img_feat.float().cpu().numpy())
                                valid_paths.append(path)
                                
                        except Exception as e:
                            print(f"[ERROR] Huge image failed: {path} - {e}")
                            torch.cuda.empty_cache()
                    else:
                        # 标准图像: 累积到 batch
                        current_batch_tensors.append(processed)
                        current_batch_paths.append(path)
                        
                        if len(current_batch_tensors) >= self.batch_size:
                            self._flush_batch(
                                current_batch_tensors, current_batch_paths,
                                feature_list, valid_paths
                            )
                            current_batch_tensors = []
                            current_batch_paths = []
                
                # Flush 剩余的 batch
                if current_batch_tensors:
                    self._flush_batch(
                        current_batch_tensors, current_batch_paths,
                        feature_list, valid_paths
                    )

            # 保存结果
            if feature_list:
                try:
                    os.makedirs(output_dir, exist_ok=True)
                    
                    # 压缩为 float16 节省空间
                    all_features = np.concatenate(feature_list, axis=0).astype(np.float16)
                    
                    npy_path = os.path.join(output_dir, f"features_{shard_id}.npy")
                    txt_path = os.path.join(output_dir, f"valid_paths_{shard_id}.txt")
                    
                    np.save(npy_path, all_features)
                    with open(txt_path, 'w') as f:
                        for p in valid_paths:
                            f.write(f"{p}\n")
                    
                    # 随机清理缓存
                    if random.random() < 0.1:
                        torch.cuda.empty_cache()
                    
                    return {
                        "shard_id": shard_id,
                        "count": len(valid_paths),
                        "status": "SUCCESS",
                        "hostname": self.hostname,
                        "error_msg": ""
                    }
                    
                except (OSError, IOError) as e:
                    print(f"[ERROR] Save failed (I/O error) for {shard_id}: {e}")
                    return {
                        "shard_id": shard_id,
                        "count": 0,
                        "status": "ERROR_IO",
                        "hostname": self.hostname,
                        "error_msg": f"Save I/O error: {str(e)}"
                    }
                except Exception as e:
                    print(f"[ERROR] Save failed for {shard_id}: {e}")
                    return {
                        "shard_id": shard_id,
                        "count": 0,
                        "status": "ERROR_IO",
                        "hostname": self.hostname,
                        "error_msg": f"Save error: {str(e)}"
                    }
            else:
                print(f"[WARN] {self.hostname}: 0 features for {shard_id}")
                return {
                    "shard_id": shard_id,
                    "count": 0,
                    "status": "SKIP",
                    "hostname": self.hostname,
                    "error_msg": "No valid images processed"
                }

        except (OSError, IOError) as e:
            print(f"[ERROR] Failed to process shard {json_path} (I/O error): {e}")
            return {
                "shard_id": shard_id,
                "count": 0,
                "status": "ERROR_IO",
                "hostname": self.hostname,
                "error_msg": f"I/O error: {str(e)}"
            }
        except Exception as e:
            print(f"[ERROR] Failed to process shard {json_path}: {e}")
            import traceback
            traceback.print_exc()
            return {
                "shard_id": "error",
                "count": 0,
                "status": "ERROR_IO",
                "hostname": self.hostname,
                "error_msg": f"Unexpected error: {str(e)}"
            }

    def _extract_items(self, data: Any) -> List[Any]:
        """从 JSON 数据中提取文件列表"""
        items = []
        if isinstance(data, dict):
            if 'images' in data:
                items = data['images']
            elif 'files' in data:
                items = data['files']
            else:
                for k, v in data.items():
                    if k == 'meta':
                        continue
                    if isinstance(v, dict):
                        items.append({'path': k, **v})
                    else:
                        items.append({'path': k})
        elif isinstance(data, list):
            items = data
        return items

    def _flush_batch(self, tensors: List[torch.Tensor], paths: List[str],
                     feature_list: List[np.ndarray], valid_paths: List[str]):
        """批量推理并保存结果"""
        if not tensors:
            return
        
        try:
            batch = torch.cat(tensors, dim=0).to(self.device, dtype=self.dtype)
            feats = self.model(batch)
            feature_list.append(feats.float().cpu().numpy())
            valid_paths.extend(paths)
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"[OOM] Batch flush failed on {self.hostname}. Cleaning cache.")
                torch.cuda.empty_cache()
                
                # 尝试逐个处理
                for tensor, path in zip(tensors, paths):
                    try:
                        single = tensor.to(self.device, dtype=self.dtype)
                        feat = self.model(single)
                        feature_list.append(feat.float().cpu().numpy())
                        valid_paths.append(path)
                    except:
                        pass
            else:
                print(f"[ERROR] Batch flush failed: {e}")


@ray.remote(num_gpus=1, num_cpus=8)
class SigLIP2Actor(SigLIP2Engine):
    """
    SigLIP2 特征提取 Actor
    继承自 SigLIP2Engine，作为 Ray Actor 使用
    """
    pass


@ray.remote(num_gpus=1, num_cpus=8)
class SigLIP2ActorPrefetch(SigLIP2Engine):
    """
    带预取功能的 SigLIP2 Actor
    使用双缓冲实现 IO 和计算的完全重叠
    """
    
    def extract_shard_prefetch(self, json_path: str, output_dir: str, 
                                ar_strategy: str = 'crop') -> Dict[str, Any]:
        """
        使用预取的 shard 处理（更高效的 IO 重叠）
        
        Returns:
            {
                "shard_id": str,
                "count": int,
                "status": "SUCCESS" | "SKIP" | "ERROR_IO" | "FATAL_MOUNT_ERROR",
                "hostname": str,
                "error_msg": str
            }
        """
        from processor import ImageProcessor
        import queue
        import threading
        
        shard_name = os.path.splitext(os.path.basename(json_path))[0]
        shard_id = shard_name
        
        # 熔断阈值定义
        ABORT_THRESHOLD_RATIO = 0.8
        MIN_ITEMS_FOR_ABORT = 100
        
        # 错误计数器 - 区分文件不存在和真正的 I/O 错误
        file_not_found_count = 0  # 文件不存在（数据源问题）
        real_io_error_count = 0   # 真正的 I/O 错误（NFS 挂载问题）
        io_error_count = 0  # 所有错误的总和
        total_processed = 0
        
        try:
            if not os.path.exists(json_path):
                return {
                    "shard_id": shard_id,
                    "count": 0,
                    "status": "ERROR_IO",
                    "hostname": self.hostname,
                    "error_msg": f"JSON file not found: {json_path}"
                }

            with open(json_path, 'r') as f:
                data = json.load(f)
            
            global_meta = data.get('meta', {}) if isinstance(data, dict) else {}
            
            # 检查是否为 2P 数据（多帧堆叠数据，需要按帧索引读取）
            is_2p_shard = global_meta.get('is_2p', False)
            
            # 如果没有 type_label，根据 meta 中的 height 和 width 计算 AR 来判断
            if 'type_label' not in global_meta:
                h = global_meta.get('height', -1)
                w = global_meta.get('width', -1)
                if h > 0 and w > 0:
                    ar = w / h
                    # 判断是否为 huge（h 和 w 都大于 2048）
                    is_huge = h > 2048 and w > 2048
                    # 使用与 sharding.py 相同的 AR 阈值
                    if ar <= 0.8:
                        shape_label = 'portrait'
                    elif ar < 1.2:
                        shape_label = 'square'
                    else:
                        shape_label = 'landscape'
                    
                    # 组合 type_label
                    if is_huge:
                        global_type_label = f'huge_{shape_label}'
                    else:
                        global_type_label = f'standard_{shape_label}' if shape_label != 'square' else 'standard_small_square'
                else:
                    global_type_label = 'standard_small_square'  # 默认值
            else:
                global_type_label = global_meta.get('type_label', 'standard_small_square')
            
            items = self._extract_items(data)
            
            if not items:
                return {
                    "shard_id": shard_id,
                    "count": 0,
                    "status": "SKIP",
                    "hostname": self.hostname,
                    "error_msg": "No items found in shard"
                }

            processor = ImageProcessor(ar_strategy=ar_strategy)
            
            # 双缓冲队列
            prefetch_queue = queue.Queue(maxsize=2)
            done_event = threading.Event()
            
            feature_list = []
            valid_paths = []
            
            def prefetch_worker():
                """后台预取线程"""
                nonlocal io_error_count, file_not_found_count, real_io_error_count, total_processed
                
                batch_tensors = []
                batch_paths = []
                
                def load_single(item):
                    nonlocal io_error_count, file_not_found_count, real_io_error_count, total_processed
                    
                    if isinstance(item, str):
                        path = item
                        type_label = global_type_label
                        frame_idx = None  # 普通模式
                    else:
                        path = item.get('path') or item.get('image_path')
                        item_meta = item.get('meta', {})
                        type_label = item_meta.get('type_label') or item.get('type_label') or global_type_label
                        # 2P 模式：获取帧索引
                        frame_idx = item.get('frame_idx') if is_2p_shard else None
                    
                    total_processed += 1
                    
                    if not path:
                        file_not_found_count += 1
                        io_error_count += 1
                        return None
                    
                    # 检查文件是否存在（I/O 操作）
                    try:
                        if not os.path.exists(path):
                            # 文件不存在 - 数据源问题，不是 NFS 问题
                            file_not_found_count += 1
                            io_error_count += 1
                            return None
                    except (OSError, IOError) as e:
                        # 真正的 I/O 错误（NFS 问题）
                        real_io_error_count += 1
                        io_error_count += 1
                        return None
                    
                    try:
                        # 2P 模式传入 frame_idx，普通模式为 None
                        processed = processor.process(path, type_label, frame_idx=frame_idx)
                        # 返回时包含 frame_idx 以便后续构建唯一标识
                        if frame_idx is not None:
                            return (f"{path}#frame{frame_idx}", processed)
                        else:
                            return (path, processed)
                    except (OSError, IOError) as e:
                        # 真正的 I/O 错误
                        real_io_error_count += 1
                        io_error_count += 1
                        return None
                    except FileNotFoundError:
                        file_not_found_count += 1
                        io_error_count += 1
                        return None
                    except:
                        return None
                
                with ThreadPoolExecutor(max_workers=self.io_workers) as executor:
                    # 使用 as_completed 实现流式处理，避免内存堆积
                    # 限制同时提交的任务数量 = io_workers * 2
                    max_pending = self.io_workers * 4  # 128 张图像缓冲（io_workers=32 时）
                    futures = {}
                    items_iter = iter(items)
                    
                    # 初始填充
                    for _ in range(min(max_pending, len(items))):
                        try:
                            item = next(items_iter)
                            future = executor.submit(load_single, item)
                            futures[future] = item
                        except StopIteration:
                            break
                    
                    while futures:
                        # 等待任意一个完成
                        done, _ = concurrent.futures.wait(
                            futures, 
                            return_when=concurrent.futures.FIRST_COMPLETED
                        )
                        
                        for future in done:
                            futures.pop(future)
                            
                            # 补充新任务
                            try:
                                item = next(items_iter)
                                new_future = executor.submit(load_single, item)
                                futures[new_future] = item
                            except StopIteration:
                                pass
                            
                            # 处理结果
                            res = future.result()
                        if res is None:
                            continue
                        path, processed = res
                        
                        if isinstance(processed, list):
                            # Huge image - 先发送当前 batch
                            if batch_tensors:
                                batch = torch.cat(batch_tensors, dim=0)
                                prefetch_queue.put(('batch', batch, batch_paths.copy()))
                                batch_tensors = []
                                batch_paths = []
                            # 发送 huge image
                            patches = torch.cat(processed, dim=0)
                            prefetch_queue.put(('huge', patches, [path]))
                        else:
                            batch_tensors.append(processed)
                            batch_paths.append(path)
                            
                            if len(batch_tensors) >= self.batch_size:
                                batch = torch.cat(batch_tensors, dim=0)
                                prefetch_queue.put(('batch', batch, batch_paths.copy()))
                                batch_tensors = []
                                batch_paths = []
                
                # 发送剩余的 batch
                if batch_tensors:
                    batch = torch.cat(batch_tensors, dim=0)
                    prefetch_queue.put(('batch', batch, batch_paths.copy()))
                
                done_event.set()
                
                # 检查熔断（在 worker 线程中）
                # 只根据"真正的 I/O 错误"来判断是否是 NFS 问题
                if total_processed >= MIN_ITEMS_FOR_ABORT:
                    real_io_ratio = real_io_error_count / total_processed
                    total_error_ratio = io_error_count / total_processed
                    
                    # 只有"真正的 I/O 错误"比例高时才认为是 NFS 问题
                    if real_io_ratio >= 0.5:  # 50% 以上是真正的 I/O 错误
                        # 发送 ABORT 信号（NFS 问题）
                        prefetch_queue.put(('ABORT', None, None))
                    elif total_error_ratio >= ABORT_THRESHOLD_RATIO and file_not_found_count > 0:
                        # 如果大部分是"文件不存在"，只是警告，不发送 ABORT
                        print(f"[WARN] Shard {shard_id}: {file_not_found_count} files not found, "
                              f"{real_io_error_count} I/O errors. Data source issue, NOT NFS problem.")
            
            # 启动预取线程
            prefetch_thread = threading.Thread(target=prefetch_worker, daemon=True)
            prefetch_thread.start()
            
            # 主线程：GPU 推理
            abort_detected = False
            with torch.no_grad():
                while True:
                    try:
                        item = prefetch_queue.get(timeout=0.1)
                    except queue.Empty:
                        if done_event.is_set() and prefetch_queue.empty():
                            break
                        continue
                    
                    item_type, tensor, paths = item
                    
                    # 检查 ABORT 信号
                    if item_type == 'ABORT':
                        abort_detected = True
                        break
                    
                    try:
                        tensor = tensor.to(self.device, dtype=self.dtype)
                        
                        if item_type == 'huge':
                            # Huge image: 分 batch 处理后取平均
                            patch_feats = []
                            for i in range(0, tensor.shape[0], self.batch_size):
                                batch = tensor[i:i+self.batch_size]
                                patch_feats.append(self.model(batch))
                            
                            feats = torch.cat(patch_feats, dim=0)
                            img_feat = feats.mean(dim=0, keepdim=True)
                            feature_list.append(img_feat.float().cpu().numpy())
                            valid_paths.extend(paths)
                        else:
                            feats = self.model(tensor)
                            feature_list.append(feats.float().cpu().numpy())
                            valid_paths.extend(paths)
                            
                    except Exception as e:
                        print(f"[ERROR] Inference failed: {e}")
                        torch.cuda.empty_cache()
            
            prefetch_thread.join(timeout=5)
            
            # 检查熔断 - 区分文件不存在和真正的 I/O 错误
            if total_processed > 0:
                real_io_ratio = real_io_error_count / total_processed
                total_error_ratio = io_error_count / total_processed
                
                # 只有"真正的 I/O 错误"比例高时才认为是 NFS 问题
                if abort_detected or real_io_ratio >= 0.5:
                    print(f"[ABORT] Shard {shard_id} aborted on {self.hostname}. "
                          f"Bad mount detected: {real_io_error_count}/{total_processed} real I/O errors ({real_io_ratio:.1%})")
                    return {
                        "shard_id": shard_id,
                        "count": 0,
                        "status": "FATAL_MOUNT_ERROR",
                        "hostname": self.hostname,
                        "error_msg": f"High real I/O error rate ({real_io_error_count}/{total_processed} = {real_io_ratio:.1%})"
                    }
                elif total_error_ratio >= ABORT_THRESHOLD_RATIO:
                    # 大部分是"文件不存在"，这是数据源问题，不是 NFS 问题
                    print(f"[WARN] Shard {shard_id} on {self.hostname}: "
                          f"{file_not_found_count} files not found, {real_io_error_count} I/O errors. "
                          f"Data source issue, NOT NFS problem. Continuing with available files.")
            
            # 保存结果
            if feature_list:
                try:
                os.makedirs(output_dir, exist_ok=True)
                all_features = np.concatenate(feature_list, axis=0).astype(np.float16)
                
                npy_path = os.path.join(output_dir, f"features_{shard_id}.npy")
                txt_path = os.path.join(output_dir, f"valid_paths_{shard_id}.txt")
                
                np.save(npy_path, all_features)
                with open(txt_path, 'w') as f:
                    for p in valid_paths:
                        f.write(f"{p}\n")
                
                    return {
                        "shard_id": shard_id,
                        "count": len(valid_paths),
                        "status": "SUCCESS",
                        "hostname": self.hostname,
                        "error_msg": ""
                    }
                except (OSError, IOError) as e:
                    return {
                        "shard_id": shard_id,
                        "count": 0,
                        "status": "ERROR_IO",
                        "hostname": self.hostname,
                        "error_msg": f"Save I/O error: {str(e)}"
                    }
                except Exception as e:
                    return {
                        "shard_id": shard_id,
                        "count": 0,
                        "status": "ERROR_IO",
                        "hostname": self.hostname,
                        "error_msg": f"Save error: {str(e)}"
                    }
            else:
                return {
                    "shard_id": shard_id,
                    "count": 0,
                    "status": "SKIP",
                    "hostname": self.hostname,
                    "error_msg": "No valid images processed"
                }

        except (OSError, IOError) as e:
            print(f"[ERROR] Failed to process shard {json_path} (I/O error): {e}")
            return {
                "shard_id": shard_id,
                "count": 0,
                "status": "ERROR_IO",
                "hostname": self.hostname,
                "error_msg": f"I/O error: {str(e)}"
            }
        except Exception as e:
            print(f"[ERROR] Failed to process shard {json_path}: {e}")
            return {
                "shard_id": "error",
                "count": 0,
                "status": "ERROR_IO",
                "hostname": self.hostname,
                "error_msg": f"Unexpected error: {str(e)}"
            }

