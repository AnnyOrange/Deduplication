"""
SigLIP2 图像预处理器
负责将各种格式的图像转换为模型可接受的输入格式

支持两种数据模式：
1. 普通模式：每个文件是一张 2D 图像
2. 2P 模式：每个文件是多帧堆叠的 3D/4D 数据 (t, z, h, w)，需要按 frame_idx 读取
"""
import cv2
import tifffile  # 用于读取多帧 TIFF

import numpy as np
import torch
from typing import List, Tuple, Union, Optional
from transformers import AutoProcessor

cv2.setNumThreads(1)


class ImageProcessor:
    """
    SigLIP2 专用图像预处理器
    支持 384x384 输入分辨率
    """
    
    TARGET_SIZE = 384  # SigLIP2 默认输入尺寸
    
    def __init__(self, ar_strategy: str = 'crop', target_size: int = None):
        """
        Args:
            ar_strategy: 'crop', 'warp', or 'tile' for handling non-square images.
            target_size: 目标尺寸，默认 384
        """
        self.ar_strategy = ar_strategy
        self.target_size = target_size or self.TARGET_SIZE
        
    def load_and_normalize(self, path: str, frame_idx: Optional[int] = None) -> np.ndarray:
        """
        读取图像并归一化到 0-1
        支持 16-bit TIFF, 8-bit 常规图像
        
        Args:
            path: 图像文件路径
            frame_idx: 帧索引（仅用于 2P 多帧数据）。
                       如果为 None，读取整个图像（普通模式）。
                       如果指定，从多帧 TIFF 中读取指定帧（2P 模式）。
        
        Returns: float32 HWC image (0-1)
        """
        if frame_idx is not None:
            # 2P 模式：使用 tifffile 按帧读取
            img = self._load_frame_from_stack(path, frame_idx)
        else:
            # 普通模式：使用 cv2 读取整个图像
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        
        if img is None:
            raise ValueError(f"Failed to read image: {path}" + (f" (frame_idx={frame_idx})" if frame_idx is not None else ""))

        # 归一化到 0-1
        if img.dtype == np.uint16:
            img = img.astype(np.float32) / 65535.0
        elif img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        else:
            if np.issubdtype(img.dtype, np.floating):
                # 已经是浮点，检查范围
                if img.max() > 1.0:
                    img = img / img.max()
            else:
                img = img.astype(np.float32) / np.iinfo(img.dtype).max

        # 转换为 RGB (H, W, 3) 格式
        if len(img.shape) == 2:
            # 2D 灰度图 (H, W) -> RGB
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif len(img.shape) == 3:
            # 检测是 channels-first (C, H, W) 还是 channels-last (H, W, C)
            # 判断逻辑：如果第一维是 3 且最后一维不是 3，认为是 channels-first
            is_channels_first = (img.shape[0] == 3 and img.shape[2] != 3)
            # 或者：如果第一维是 1-4（典型通道数）且远小于其他两维
            if not is_channels_first and img.shape[0] in [1, 2, 3, 4]:
                # 如果第一维是小数字，且其他两维都明显更大，可能是 channels-first
                if img.shape[1] > 10 and img.shape[2] > 10 and img.shape[0] < min(img.shape[1], img.shape[2]):
                    is_channels_first = True
            
            if is_channels_first:
                # (C, H, W) -> (H, W, C)
                img = np.transpose(img, (1, 2, 0))
            
            # 现在 img 应该是 (H, W, C) 格式
            c = img.shape[2]
            if c == 1:
                # 单通道 (H, W, 1) -> 先 squeeze 成 (H, W) -> RGB
                img = cv2.cvtColor(img.squeeze(axis=2), cv2.COLOR_GRAY2RGB)
            elif c == 3:
                # 3 通道，假设是 BGR（OpenCV 默认）-> RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            elif c == 4:
                # 4 通道（BGRA）-> RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            else:
                # 其他通道数（如 2 通道），取第一个通道作为灰度
                img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
        else:
            raise ValueError(f"Unexpected image shape: {img.shape}")

        return img
    
    def _load_frame_from_stack(self, path: str, frame_idx: int) -> np.ndarray:
        """
        从多帧 TIFF 文件中读取指定帧
        
        2P 数据通常是 (T, Z, H, W) 或 (T*Z, H, W) 格式
        frame_idx 是展平后的索引，对应第 frame_idx 个 (H, W) 切片
        
        Args:
            path: TIFF 文件路径
            frame_idx: 帧索引（从 0 开始）
        
        Returns:
            np.ndarray: (H, W) 的 2D 图像
        """
        try:
            with tifffile.TiffFile(path) as tif:
                # 获取所有页面
                pages = tif.pages
                
                if frame_idx >= len(pages):
                    # 如果 frame_idx 超出范围，尝试把整个数据读入并按索引取
                    data = tif.asarray()
                    
                    # 展平前面的维度
                    # 假设数据是 (T, Z, H, W) 或 (N, H, W)，最后两维是 H, W
                    if len(data.shape) == 2:
                        # 只有一帧
                        return data
                    elif len(data.shape) == 3:
                        # (N, H, W)
                        if frame_idx >= data.shape[0]:
                            raise ValueError(f"frame_idx {frame_idx} out of range for shape {data.shape}")
                        return data[frame_idx]
                    elif len(data.shape) == 4:
                        # (T, Z, H, W) -> 展平为 (T*Z, H, W)
                        t, z, h, w = data.shape
                        data_flat = data.reshape(t * z, h, w)
                        if frame_idx >= data_flat.shape[0]:
                            raise ValueError(f"frame_idx {frame_idx} out of range for shape {data.shape}")
                        return data_flat[frame_idx]
                    else:
                        # 更高维度，尝试取最后两维
                        flat_shape = (-1,) + data.shape[-2:]
                        data_flat = data.reshape(flat_shape)
                        if frame_idx >= data_flat.shape[0]:
                            raise ValueError(f"frame_idx {frame_idx} out of range for shape {data.shape}")
                        return data_flat[frame_idx]
                else:
                    # 直接读取指定页面（更高效，不需要读取整个文件）
                    return pages[frame_idx].asarray()
                    
        except Exception as e:
            raise ValueError(f"Failed to read frame {frame_idx} from {path}: {e}")

    def get_target_size(self, type_label: str) -> int:
        """根据类型标签返回目标尺寸（SigLIP2 统一使用 384）"""
        # SigLIP2 固定使用 384x384
        if "huge" in type_label:
            return 384  # patch size for huge images
        return self.target_size

    def process(self, path: str, type_label: str = "standard_small_square", frame_idx: Optional[int] = None) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        主处理入口
        
        Args:
            path: 图像文件路径
            type_label: 类型标签，用于决定处理策略
            frame_idx: 帧索引（仅用于 2P 多帧数据）。如果为 None，读取整个图像。
        
        Returns:
            Single Tensor (1, 3, H, W) for standard images
            List of Tensors for huge/tiled images
        """
        img = self.load_and_normalize(path, frame_idx=frame_idx)
        
        is_huge = "huge" in type_label
        is_square = "square" in type_label
        target_size = self.get_target_size(type_label)

        if is_huge:
            return self._process_huge(img)
        
        if is_square:
            return self._process_simple_resize(img, target_size)
        
        # 非正方形图像处理策略
        if self.ar_strategy == 'crop':
            return self._process_crop(img, target_size)
        elif self.ar_strategy == 'warp':
            return self._process_simple_resize(img, target_size)
        elif self.ar_strategy == 'tile':
            return self._process_tile(img, target_size)
        else:
            return self._process_crop(img, target_size)

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """
        转换为 Tensor（保持 minmax 归一化 [0, 1]，与训练时一致）
        输入: float32 HWC (0-1)
        输出: Tensor (1, C, H, W) float32 [0, 1]
        """
        # HWC -> CHW
        img = img.transpose(2, 0, 1)
        return torch.from_numpy(img).unsqueeze(0).float()

    def _process_simple_resize(self, img: np.ndarray, target_size: int) -> torch.Tensor:
        """直接 resize 到目标尺寸（可能变形）"""
        resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        return self._to_tensor(resized)

    def _process_crop(self, img: np.ndarray, target_size: int) -> torch.Tensor:
        """保持宽高比 resize + 中心裁剪"""
        h, w = img.shape[:2]
        
        # 使用 ceil 确保短边至少等于 target_size（避免浮点精度问题）
        scale = target_size / min(h, w)
        new_h, new_w = int(np.ceil(h * scale)), int(np.ceil(w * scale))
        
        # 确保短边至少为 target_size
        new_h = max(new_h, target_size)
        new_w = max(new_w, target_size)
        
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # 中心裁剪（确保 start 不为负）
        start_x = max(0, (new_w - target_size) // 2)
        start_y = max(0, (new_h - target_size) // 2)
        cropped = resized[start_y:start_y+target_size, start_x:start_x+target_size]
        return self._to_tensor(cropped)

    def _process_tile(self, img: np.ndarray, target_size: int) -> List[torch.Tensor]:
        """将图像切分成多个 tile"""
        h, w = img.shape[:2]
        
        # 使用 ceil 确保短边至少等于 target_size（避免浮点精度问题）
        scale = target_size / min(h, w)
        new_h, new_w = int(np.ceil(h * scale)), int(np.ceil(w * scale))
        
        # 确保短边至少为 target_size
        new_h = max(new_h, target_size)
        new_w = max(new_w, target_size)
        
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        crops = []
        for y in range(0, new_h, target_size):
            for x in range(0, new_w, target_size):
                patch = np.zeros((target_size, target_size, 3), dtype=np.float32)
                
                end_y = min(y + target_size, new_h)
                end_x = min(x + target_size, new_w)
                
                h_slice = end_y - y
                w_slice = end_x - x
                
                patch[:h_slice, :w_slice] = resized[y:end_y, x:end_x]
                crops.append(self._to_tensor(patch))
        
        return crops

    def _process_huge(self, img: np.ndarray) -> List[torch.Tensor]:
        """
        处理超大图像:
        1. 将长边 resize 到中间分辨率（如 1536）
        2. 切成多个 384x384 patches
        """
        INTERMEDIATE_LONG_EDGE = 1536  # 适配 SigLIP2 的 384 patch
        PATCH_SIZE = self.target_size  # 384
        MIN_EDGE = PATCH_SIZE  # 短边最小值，确保 resize 后不会太小
        
        h, w = img.shape[:2]
        
        # 处理极端宽高比：如果图像太窄或太扁，直接 resize 到 PATCH_SIZE x PATCH_SIZE
        aspect_ratio = max(h, w) / max(min(h, w), 1)  # 避免除以 0
        if aspect_ratio > 10 or h < MIN_EDGE or w < MIN_EDGE:
            # 极端宽高比或尺寸太小，直接 resize 到 PATCH_SIZE x PATCH_SIZE
            resized = cv2.resize(img, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_CUBIC)
            return [self._to_tensor(resized)]
        
        # 正常处理：按比例缩放，确保短边至少为 PATCH_SIZE
        scale = INTERMEDIATE_LONG_EDGE / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        # 确保短边至少为 PATCH_SIZE
        if min(new_h, new_w) < PATCH_SIZE:
            # 重新计算 scale，确保短边至少为 PATCH_SIZE
            scale = PATCH_SIZE / min(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
        
        # 确保 new_h 和 new_w 至少为 1（避免 resize 错误）
        new_h = max(1, new_h)
        new_w = max(1, new_w)
        
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        patches = []
        
        # 确保至少一个 patch
        if new_h < PATCH_SIZE or new_w < PATCH_SIZE:
            padded = np.zeros((max(new_h, PATCH_SIZE), max(new_w, PATCH_SIZE), 3), dtype=np.float32)
            padded[:new_h, :new_w] = resized
            return [self._to_tensor(padded[:PATCH_SIZE, :PATCH_SIZE])]

        # 非重叠网格切分
        stride = PATCH_SIZE
        
        for y in range(0, new_h, stride):
            for x in range(0, new_w, stride):
                patch = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.float32)
                
                end_y = min(y + PATCH_SIZE, new_h)
                end_x = min(x + PATCH_SIZE, new_w)
                
                h_slice = end_y - y
                w_slice = end_x - x
                
                patch[:h_slice, :w_slice] = resized[y:end_y, x:end_x]
                patches.append(self._to_tensor(patch))
                
        return patches


class BatchProcessor:
    """
    批量图像处理器 - IO 优先设计
    使用多线程并行加载图像
    
    支持两种模式：
    1. 普通模式：paths 是文件路径列表
    2. 2P 模式：items 是包含 {"path": ..., "frame_idx": ...} 的字典列表
    """
    
    def __init__(self, ar_strategy: str = 'crop', num_workers: int = 8):
        self.processor = ImageProcessor(ar_strategy=ar_strategy)
        self.num_workers = num_workers
        
    def process_batch(self, paths: List[str], type_labels: List[str] = None) -> Tuple[List[torch.Tensor], List[str]]:
        """
        并行处理一批图像（普通模式）
        Returns:
            tensors: 处理后的 tensor 列表
            valid_paths: 成功处理的路径列表
        """
        from concurrent.futures import ThreadPoolExecutor
        
        if type_labels is None:
            type_labels = ["standard_small_square"] * len(paths)
        
        def process_single(args):
            path, type_label = args
            try:
                return (path, self.processor.process(path, type_label))
            except Exception as e:
                return (path, None)
        
        tensors = []
        valid_paths = []
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            results = executor.map(process_single, zip(paths, type_labels))
            
            for path, tensor in results:
                if tensor is not None:
                    tensors.append(tensor)
                    valid_paths.append(path)
        
        return tensors, valid_paths
    
    def process_batch_2p(self, items: List[dict], type_labels: List[str] = None) -> Tuple[List[torch.Tensor], List[dict]]:
        """
        并行处理一批 2P 多帧图像
        
        Args:
            items: 字典列表，每个字典包含 {"path": str, "frame_idx": int, ...}
            type_labels: 类型标签列表
        
        Returns:
            tensors: 处理后的 tensor 列表
            valid_items: 成功处理的 item 列表（包含 path 和 frame_idx）
        """
        from concurrent.futures import ThreadPoolExecutor
        
        if type_labels is None:
            type_labels = ["standard_small_square"] * len(items)
        
        def process_single(args):
            item, type_label = args
            path = item.get("path") or item.get("image_path")
            frame_idx = item.get("frame_idx")
            try:
                tensor = self.processor.process(path, type_label, frame_idx=frame_idx)
                return (item, tensor)
            except Exception as e:
                return (item, None)
        
        tensors = []
        valid_items = []
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            results = executor.map(process_single, zip(items, type_labels))
            
            for item, tensor in results:
                if tensor is not None:
                    tensors.append(tensor)
                    valid_items.append(item)
        
        return tensors, valid_items

