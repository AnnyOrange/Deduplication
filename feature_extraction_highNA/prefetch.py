"""
预取队列逻辑
负责 IO 和 GPU 计算的并行化
"""
import queue
import threading
import torch
from typing import Dict, List, Any, Generator


def process_item(item: Dict, volume, file_path: str, processor) -> tuple:
    """
    处理单个 item，返回 (tensor, unique_key)
    """
    frame_idx = item.get('frame_idx', 0)
    channel_idx = int(item.get('channel_idx', 0) or 0)
    expected_channel_count = int(
        item.get('expected_channel_count', item.get('channel_count', 1)) or 1
    )
    
    orig_size = item.get('original_size')
    known_h, known_w = (orig_size[0], orig_size[1]) if orig_size and len(orig_size) == 2 else (None, None)
    type_label = item.get('type_label', 'standard_small_square')
    
    tensor = processor.process(
        data=volume,
        frame_idx=frame_idx,
        channel_idx=channel_idx,
        expected_channel_count=expected_channel_count,
        known_h=known_h,
        known_w=known_w,
        type_label=type_label
    )
    
    # 生成唯一 key
    key_parts = [file_path]
    if frame_idx is not None:
        key_parts.append(f"frame{frame_idx}")
    if expected_channel_count > 1:
        key_parts.append(f"ch{channel_idx}")
    
    return tensor, "#".join(key_parts)


def process_batch_items(
    batch_items: List[Dict], 
    volume, 
    file_path: str, 
    processor
) -> Generator:
    """批量处理一组 items，yield (item_type, tensor, keys)"""
    batch_tensors = []
    batch_keys = []
    
    for item in batch_items:
        try:
            tensor, key = process_item(item, volume, file_path, processor)
            
            if isinstance(tensor, list):  # Tile 模式
                if batch_tensors:
                    yield 'batch', torch.cat(batch_tensors, dim=0), batch_keys
                    batch_tensors, batch_keys = [], []
                yield 'tiles', torch.cat(tensor, dim=0), [key]
            else:
                batch_tensors.append(tensor)
                batch_keys.append(key)
        except Exception as e:
            print(f"[WARN] Frame failed: {file_path} frame={item.get('frame_idx')} - {e}")
    
    if batch_tensors:
        yield 'batch', torch.cat(batch_tensors, dim=0), batch_keys


def run_prefetch_worker(
    file_groups: Dict[str, List[Dict]],
    processor,
    batch_size: int,
    prefetch_queue: queue.Queue,
    done_event: threading.Event,
    error_holder: Dict
):
    """
    后台预取线程：批量切片优化
    
    - 快速路径 (frames >= batch_size): 直接按 batch 分组
    - 慢速路径 (frames < batch_size): 跨文件累积
    """
    try:
        buffer_tensors, buffer_keys = [], []
        
        for file_path, items in file_groups.items():
            volume = processor.load_volume(file_path)
            if volume is None:
                print(f"[ERROR] Failed to load volume: {file_path}")
                continue
            
            num_items = len(items)
            
            # 快速路径：帧数 >= batch_size
            if num_items >= batch_size:
                # 先 flush 缓冲区
                if buffer_tensors:
                    prefetch_queue.put(('batch', torch.cat(buffer_tensors, dim=0), buffer_keys.copy()))
                    buffer_tensors, buffer_keys = [], []
                
                # 按 batch_size 切片
                for start in range(0, num_items, batch_size):
                    batch_items = items[start:start + batch_size]
                    for item_type, tensor, keys in process_batch_items(batch_items, volume, file_path, processor):
                        prefetch_queue.put((item_type, tensor, keys))
            
            # 慢速路径：帧数 < batch_size，跨文件累积
            else:
                for item in items:
                    try:
                        tensor, key = process_item(item, volume, file_path, processor)
                        
                        if isinstance(tensor, list):
                            if buffer_tensors:
                                prefetch_queue.put(('batch', torch.cat(buffer_tensors, dim=0), buffer_keys.copy()))
                                buffer_tensors, buffer_keys = [], []
                            prefetch_queue.put(('tiles', torch.cat(tensor, dim=0), [key]))
                        else:
                            buffer_tensors.append(tensor)
                            buffer_keys.append(key)
                            
                            if len(buffer_tensors) >= batch_size:
                                prefetch_queue.put(('batch', torch.cat(buffer_tensors, dim=0), buffer_keys.copy()))
                                buffer_tensors, buffer_keys = [], []
                    except Exception as e:
                        print(f"[WARN] Frame failed: {file_path} frame={item.get('frame_idx')} - {e}")
            
            del volume
        
        # 发送剩余数据
        if buffer_tensors:
            prefetch_queue.put(('batch', torch.cat(buffer_tensors, dim=0), buffer_keys))
    
    except Exception as e:
        error_holder["error"] = str(e)
    finally:
        done_event.set()

