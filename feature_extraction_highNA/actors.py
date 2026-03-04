"""
HighNA 专用 Ray Actor
File-Atomic 设计：按文件分组 -> 加载卷 -> 批量推理
"""
import ray
import torch
import numpy as np
import os
import json
import queue
import threading
from typing import List, Dict, Any, Optional
from collections import defaultdict

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


@ray.remote(num_gpus=1, num_cpus=8)
class HighNAActor:
    """HighNA 专用特征提取 Actor"""
    
    def __init__(self, batch_size: int = 32, gpu_memory_threshold: Optional[float] = None, num_workers: int = 8):
        from gpu_utils import init_gpu, check_gpu_busy, check_gpu_memory
        
        # GPU 初始化
        self.device, self.ray_gpu_ids, self.hostname = init_gpu()
        
        # GPU 检测
        if torch.cuda.is_available():
            if gpu_memory_threshold is not None:
                check_gpu_busy(gpu_memory_threshold, self.ray_gpu_ids, self.hostname)
            check_gpu_memory(min_free_gb=8.0)
        
        # 加载模型
        self._init_model(batch_size, num_workers)
    
    def _init_model(self, batch_size: int, num_workers: int):
        """初始化模型和配置"""
        from model import build_model
        
        self.model = build_model(name="siglip2", pool="mean")
        
        # 精度设置
        if torch.cuda.is_bf16_supported():
            self.model.bfloat16()
            self.dtype = torch.bfloat16
        else:
            self.model.half()
            self.dtype = torch.float16
        
        self.model.to(self.device).eval()
        
        # 动态 batch size
        if torch.cuda.is_available():
            free_mem = torch.cuda.mem_get_info()[0] / (1024**3)
            self.batch_size = max(4, min(batch_size, int((free_mem - 2.0) / 0.15)))
        else:
            self.batch_size = 4
        
        # IO workers
        total_cpus = os.cpu_count() or 8
        self.io_workers = min(num_workers, max(4, (total_cpus - 2) // 2))
        
        print(f"✅ HighNAActor ready: batch={self.batch_size}, workers={self.io_workers}")
    
    def ping(self) -> str:
        return "pong"
    
    def get_node_info(self) -> Dict[str, Any]:
        mem_gb = torch.cuda.mem_get_info()[1] / (1024**3) if torch.cuda.is_available() else 0
        return {"hostname": self.hostname, "is_a100": mem_gb >= 38.0, "gpu_total_mem_gb": mem_gb}
    
    def extract_shard(self, json_path: str, output_dir: str, ar_strategy: str = 'crop') -> Dict[str, Any]:
        """处理单个 JSON shard 文件"""
        from processor import HighNAProcessor
        
        shard_id = os.path.splitext(os.path.basename(json_path))[0]
        
        try:
            # 读取 JSON
            if not os.path.exists(json_path):
                return self._result(shard_id, "ERROR_IO", f"JSON not found: {json_path}")
            
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            # 解析并分组
            items = self._parse_items(data)
            if not items:
                return self._result(shard_id, "SKIP", "No items found")
            
            file_groups = self._group_by_file(items)
            print(f"[INFO] {self.hostname} - {shard_id}: {len(items)} items in {len(file_groups)} files")
            
            # 处理
            processor = HighNAProcessor(ar_strategy=ar_strategy)
            features, keys = self._process(file_groups, processor)
            
            # 保存
            if features:
                return self._save(shard_id, output_dir, features, keys, len(items))
            return self._result(shard_id, "SKIP", "No features extracted")
        
        except Exception as e:
            import traceback
            traceback.print_exc()
            return self._result(shard_id, "ERROR_IO", str(e))
    
    def _parse_items(self, data) -> List[Dict]:
        """解析 JSON 数据"""
        if isinstance(data, dict):
            items = data.get('images') or data.get('files') or []
        elif isinstance(data, list):
            items = data
        else:
            items = []
        return [item for item in items if isinstance(item, dict)]
    
    def _group_by_file(self, items: List[Dict]) -> Dict[str, List[Dict]]:
        """按文件路径分组"""
        groups = defaultdict(list)
        for item in items:
            path = item.get('path') or item.get('image_path')
            if path:
                groups[path].append(item)
        return dict(groups)
    
    def _process(self, file_groups: Dict[str, List[Dict]], processor) -> tuple:
        """使用预取队列处理"""
        from prefetch import run_prefetch_worker
        
        prefetch_queue = queue.Queue(maxsize=2)
        done_event = threading.Event()
        error_holder = {"error": None}
        
        # 启动预取线程
        thread = threading.Thread(
            target=run_prefetch_worker,
            args=(file_groups, processor, self.batch_size, prefetch_queue, done_event, error_holder),
            daemon=True
        )
        thread.start()
        
        # GPU 推理
        features, keys = [], []
        with torch.no_grad():
            while True:
                try:
                    item = prefetch_queue.get(timeout=0.1)
                except queue.Empty:
                    if done_event.is_set() and prefetch_queue.empty():
                        break
                    continue
                
                item_type, tensor, batch_keys = item
                try:
                    tensor = tensor.to(self.device, dtype=self.dtype)
                    
                    if item_type == 'tiles':
                        # Tiles: 分批处理后平均
                        tile_feats = [self.model(tensor[i:i+self.batch_size]) 
                                      for i in range(0, tensor.shape[0], self.batch_size)]
                        feat = torch.cat(tile_feats, dim=0).mean(dim=0, keepdim=True)
                    else:
                        feat = self.model(tensor)
                    
                    features.append(feat.float().cpu().numpy())
                    keys.extend(batch_keys)
                except Exception as e:
                    print(f"[ERROR] Inference failed: {e}")
                    torch.cuda.empty_cache()
        
        thread.join(timeout=5)
        if error_holder["error"]:
            print(f"[WARN] Prefetch error: {error_holder['error']}")
        
        return features, keys
    
    def _save(self, shard_id: str, output_dir: str, features: List, keys: List, total: int) -> Dict:
        """保存结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        np.save(os.path.join(output_dir, f"features_{shard_id}.npy"), 
                np.concatenate(features, axis=0).astype(np.float16))
        
        with open(os.path.join(output_dir, f"valid_paths_{shard_id}.txt"), 'w') as f:
            f.write("\n".join(keys))
        
        print(f"[DONE] {self.hostname} - {shard_id}: {len(keys)}/{total} saved")
        return self._result(shard_id, "SUCCESS", "", len(keys))
    
    def _result(self, shard_id: str, status: str, msg: str = "", count: int = 0) -> Dict:
        """生成结果"""
        if status != "SUCCESS":
            print(f"[{status}] {self.hostname} - {shard_id}: {msg}")
        return {"shard_id": shard_id, "count": count, "status": status, "hostname": self.hostname, "error_msg": msg}
