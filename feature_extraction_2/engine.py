"""
SigLIP2 特征提取引擎
包含模型加载、GPU 检查、批量推理等核心逻辑
"""
import torch
import numpy as np
import os
import json
import socket
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


class SigLIP2Engine:
    """SigLIP2 特征提取引擎"""
    
    def __init__(self, batch_size: int = 32, num_workers: int = 8):
        """
        Args:
            batch_size: 推理时的 batch size
            num_workers: IO 线程数
        """
        # GPU 设备绑定
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
            self.device = torch.device("cuda:0")
        else:
            self.device = torch.device("cpu")
        
        self.hostname = socket.gethostname()
        
        # GPU 显存检查
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            free_mem, total_mem = torch.cuda.mem_get_info()
            free_mem_gb = free_mem / (1024**3)
            total_mem_gb = total_mem / (1024**3)
            print(f"[GPU] {self.hostname}: {free_mem_gb:.1f}GB free / {total_mem_gb:.1f}GB total")
            
            if free_mem_gb < 8.0:
                raise RuntimeError(f"Insufficient GPU memory: {free_mem_gb:.1f}GB < 8GB required")
        
        # 加载模型
        try:
            from model import build_model
            
            self.model = build_model(name="siglip2", pool="mean")
            
            if torch.cuda.is_bf16_supported():
                self.model.bfloat16()
                self.dtype = torch.bfloat16
            else:
                self.model.half()
                self.dtype = torch.float16
            
            self.model.to(self.device)
            self.model.eval()
            
            # 动态 Batch Size
            if torch.cuda.is_available():
                free_mem_after, _ = torch.cuda.mem_get_info()
                free_mem_gb = free_mem_after / (1024**3)
                safe_mem = max(0.5, free_mem_gb - 2.0)
                self.batch_size = min(batch_size, max(4, int(safe_mem / 0.15)))
            else:
                self.batch_size = 4
            
            # IO 配置
            self.io_workers = min(num_workers, max(4, (os.cpu_count() or 8) // 2))
            
            print(f"✅ SigLIP2 ready on {self.hostname} (batch={self.batch_size}, io_workers={self.io_workers})")
            
        except Exception as e:
            print(f"❌ Model load failed: {e}")
            raise

    def ping(self) -> str:
        """健康检查"""
        return "pong"

    def get_node_info(self) -> Dict[str, Any]:
        """返回节点信息"""
        total_mem_gb = 0
        if torch.cuda.is_available():
            _, total_mem = torch.cuda.mem_get_info()
            total_mem_gb = total_mem / (1024**3)
        return {"hostname": self.hostname, "gpu_total_mem_gb": total_mem_gb}

    def extract_shard(self, json_path: str, output_dir: str, ar_strategy: str = 'crop') -> Dict[str, Any]:
        """
        处理单个 JSON shard 文件
        
        Returns:
            {"shard_id": str, "count": int, "status": str, "hostname": str, "error_msg": str}
        """
        from processor import ImageProcessor
        
        shard_name = os.path.splitext(os.path.basename(json_path))[0]
        
        # 熔断阈值
        ABORT_THRESHOLD = 0.5  # 50% I/O 错误触发熔断
        MIN_ITEMS = 100
        
        io_error_count = 0
        total_processed = 0
        
        try:
            if not os.path.exists(json_path):
                return self._error_result(shard_name, f"JSON not found: {json_path}")

            with open(json_path, 'r') as f:
                data = json.load(f)
            
            # 解析 JSON 与任务上下文
            global_meta = data.get('meta', {}) if isinstance(data, dict) else {}
            global_type_label = self._get_type_label(global_meta)
            target_channel = int(global_meta.get("extract_channel_idx", 0) or 0)
            total_channels = int(global_meta.get("total_channels", 1) or 1)
            items = self._extract_items(data)
            task_items = self._build_task_items(
                items=items,
                global_type_label=global_type_label,
                target_channel=target_channel,
                total_channels=total_channels,
            )
            
            if not task_items:
                return {"shard_id": shard_name, "count": 0, "status": "SKIP", 
                        "hostname": self.hostname, "error_msg": "No items"}

            processor = ImageProcessor(ar_strategy=ar_strategy)
            
            feature_list = []
            valid_paths = []
            
            with torch.no_grad():
                batch_tensors = []
                batch_paths = []
                
                def load_single(item):
                    """加载单张图像"""
                    nonlocal io_error_count, total_processed
                    total_processed += 1
                    
                    path = item.get("path")
                    type_label = item.get("type_label", global_type_label)
                    target_channel = int(item.get("target_channel", 0) or 0)
                    total_channels = int(item.get("total_channels", 1) or 1)
                    if not path:
                        io_error_count += 1
                        return None
                    
                    try:
                        if not os.path.exists(path):
                            io_error_count += 1
                            return None
                        
                        tensor = processor.process(
                            path=path,
                            type_label=type_label,
                            target_channel=target_channel,
                            total_channels=total_channels,
                        )
                        key_path = self._build_output_path(path, target_channel, total_channels)
                        return (key_path, tensor)
                        
                    except (OSError, IOError):
                        io_error_count += 1
                        return None
                    except Exception:
                        return None
                
                # 多线程加载
                with ThreadPoolExecutor(max_workers=self.io_workers) as executor:
                    futures = {executor.submit(load_single, item): item for item in task_items}
                    results = [future.result() for future in as_completed(futures)]
                
                # 检查熔断
                if total_processed >= MIN_ITEMS:
                    error_ratio = io_error_count / total_processed
                    if error_ratio >= ABORT_THRESHOLD:
                        print(f"[ABORT] {self.hostname}: {shard_name} - {error_ratio:.0%} I/O errors")
                        return {"shard_id": shard_name, "count": 0, "status": "FATAL_MOUNT_ERROR",
                                "hostname": self.hostname, "error_msg": f"I/O error rate: {error_ratio:.0%}"}
                
                # 处理结果
                for res in results:
                    if res is None:
                        continue
                    
                    path, processed = res
                    
                    if isinstance(processed, list):
                        # Huge image: 先 flush 当前 batch
                        if batch_tensors:
                            self._flush_batch(batch_tensors, batch_paths, feature_list, valid_paths)
                            batch_tensors, batch_paths = [], []
                        
                        # 处理 patches
                        try:
                            patches = torch.cat(processed, dim=0).to(self.device, dtype=self.dtype)
                            patch_feats = []
                            for i in range(0, patches.shape[0], self.batch_size):
                                batch = patches[i:i+self.batch_size]
                                patch_feats.append(self.model(batch))
                            
                            if patch_feats:
                                feats = torch.cat(patch_feats, dim=0)
                                img_feat = feats.mean(dim=0, keepdim=True)
                                feature_list.append(img_feat.float().cpu().numpy())
                                valid_paths.append(path)
                        except Exception as e:
                            print(f"[ERROR] Huge image failed: {path} - {e}")
                            torch.cuda.empty_cache()
                    else:
                        batch_tensors.append(processed)
                        batch_paths.append(path)
                        
                        if len(batch_tensors) >= self.batch_size:
                            self._flush_batch(batch_tensors, batch_paths, feature_list, valid_paths)
                            batch_tensors, batch_paths = [], []
                
                # Flush 剩余
                if batch_tensors:
                    self._flush_batch(batch_tensors, batch_paths, feature_list, valid_paths)

            # 保存结果
            if feature_list:
                return self._save_results(shard_name, output_dir, feature_list, valid_paths)
            else:
                return {"shard_id": shard_name, "count": 0, "status": "SKIP",
                        "hostname": self.hostname, "error_msg": "No valid images"}

        except (OSError, IOError) as e:
            return self._error_result(shard_name, f"I/O error: {e}")
        except Exception as e:
            print(f"[ERROR] {shard_name}: {e}")
            return self._error_result(shard_name, str(e))

    def _get_type_label(self, meta: dict) -> str:
        """根据 meta 计算 type_label"""
        if 'type_label' in meta:
            return meta['type_label']
        
        h = meta.get('height', -1)
        w = meta.get('width', -1)
        
        if h > 0 and w > 0:
            ar = w / h
            is_huge = h > 2048 and w > 2048
            
            if ar <= 0.8:
                shape = 'portrait'
            elif ar < 1.2:
                shape = 'square'
            else:
                shape = 'landscape'
            
            if is_huge:
                return f'huge_{shape}'
            return f'standard_{shape}' if shape != 'square' else 'standard_small_square'
        
        return 'standard_small_square'

    def _extract_items(self, data: Any) -> List[Any]:
        """从 JSON 中提取文件列表"""
        if isinstance(data, dict):
            if 'images' in data:
                return data['images']
            if 'files' in data:
                return data['files']
            # 字典形式：key 是路径
            items = []
            for k, v in data.items():
                if k == 'meta':
                    continue
                if isinstance(v, dict):
                    items.append({'path': k, **v})
                else:
                    items.append(k)
            return items
        elif isinstance(data, list):
            return data
        return []

    def _build_task_items(
        self, items: List[Any], global_type_label: str, target_channel: int, total_channels: int
    ) -> List[Dict[str, Any]]:
        """将原始 JSON item 统一为任务上下文。"""
        normalized_items: List[Dict[str, Any]] = []
        for item in items:
            if isinstance(item, str):
                normalized_items.append(
                    {
                        "path": item,
                        "type_label": global_type_label,
                        "target_channel": target_channel,
                        "total_channels": total_channels,
                    }
                )
                continue
            if not isinstance(item, dict):
                continue
            path = item.get("path") or item.get("image_path")
            if not path:
                continue
            normalized_items.append(
                {
                    "path": path,
                    "type_label": item.get("type_label", global_type_label),
                    "target_channel": int(item.get("target_channel", target_channel) or target_channel),
                    "total_channels": int(item.get("total_channels", total_channels) or total_channels),
                }
            )
        return normalized_items

    def _build_output_path(self, path: str, target_channel: int, total_channels: int) -> str:
        """构造用于 valid_paths 的输出 key。"""
        if total_channels <= 1:
            return path
        return f"{path}#ch{target_channel}"

    def _flush_batch(self, tensors: List[torch.Tensor], paths: List[str],
                     feature_list: List[np.ndarray], valid_paths: List[str]):
        """批量推理"""
        if not tensors:
            return
        
        try:
            batch = torch.cat(tensors, dim=0).to(self.device, dtype=self.dtype)
            feats = self.model(batch)
            feature_list.append(feats.float().cpu().numpy())
            valid_paths.extend(paths)
        except RuntimeError as e:
            if "out of memory" in str(e):
                torch.cuda.empty_cache()
                # 逐个处理
                for tensor, path in zip(tensors, paths):
                    try:
                        single = tensor.to(self.device, dtype=self.dtype)
                        feat = self.model(single)
                        feature_list.append(feat.float().cpu().numpy())
                        valid_paths.append(path)
                    except RuntimeError as single_error:
                        print(f"[WARN] Single-item fallback failed: {path} - {single_error}")

    def _save_results(self, shard_name: str, output_dir: str, 
                      feature_list: List[np.ndarray], valid_paths: List[str]) -> Dict[str, Any]:
        """保存特征和路径"""
        try:
            os.makedirs(output_dir, exist_ok=True)
            
            all_features = np.concatenate(feature_list, axis=0).astype(np.float16)
            
            npy_path = os.path.join(output_dir, f"features_{shard_name}.npy")
            txt_path = os.path.join(output_dir, f"valid_paths_{shard_name}.txt")
            
            np.save(npy_path, all_features)
            with open(txt_path, 'w') as f:
                for p in valid_paths:
                    f.write(f"{p}\n")
            
            print(f"[OK] {self.hostname}: {shard_name} - {len(valid_paths)} features saved")
            
            return {"shard_id": shard_name, "count": len(valid_paths), "status": "SUCCESS",
                    "hostname": self.hostname, "error_msg": ""}
        except Exception as e:
            return self._error_result(shard_name, f"Save failed: {e}")

    def _error_result(self, shard_name: str, msg: str) -> Dict[str, Any]:
        """生成错误结果"""
        return {"shard_id": shard_name, "count": 0, "status": "ERROR_IO",
                "hostname": self.hostname, "error_msg": msg}

