"""
HighNA 专用图像预处理器 (简化版)
仅支持多维 TIFF 数据处理，强制要求外部预加载

数据流: Input (Volume Array) -> Slice by Metadata -> Tensor
"""
import cv2
import tifffile
import numpy as np
import torch
from typing import List, Optional

cv2.setNumThreads(1)


class HighNAProcessor:
    """
    HighNA 专用图像预处理器
    
    设计原则：
    - 只处理多维 TIFF 数据
    - 强制要求外部预加载卷数据
    - 基于 Sharding Metadata 进行维度定位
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
    
    # ==================== IO 层 ====================
    
    def load_volume(self, path: str) -> Optional[np.ndarray]:
        """
        【IO 核心】一次性将整个 TIFF 卷加载到内存中
        
        对于 HighNA 数据，返回 (T, Z, H, W)、(T, C, H, W) 等多维数组。
        后续切片操作将在内存中进行，避免重复的文件 IO。
        
        Args:
            path: TIFF 文件路径
            
        Returns:
            np.ndarray: 完整的卷数据，如果加载失败返回 None
        """
        try:
            with tifffile.TiffFile(path) as tif:
                return tif.series[0].asarray()
        except Exception as e:
            print(f"[ERROR] Failed to load volume: {path} - {e}")
            return None
    
    # ==================== 切片层 ====================
    
    def slice_frame(
        self,
        data: np.ndarray,
        frame_idx: int,
        channel_idx: int = 0,
        expected_channel_count: int = 1,
        known_h: Optional[int] = None,
        known_w: Optional[int] = None
    ) -> np.ndarray:
        """
        【切片核心】从预加载的卷数据中切片提取指定帧
        
        支持两种通道模式：
        1. 显式通道：数据有独立的 C 维度，例如 (T, C, H, W)
        2. 隐式通道：通道融合在 T/Z 维度中，例如 (T*C, H, W)，交替存储
        
        支持的数据格式：
        - (c, h, w), (t, h, w), (t, z, h, w)
        - (t, c, h, w), (t, h, w, c), (t, z, h, w, c) 等
        
        Args:
            data: 预加载的卷数据
            frame_idx: 帧索引（从 0 开始，逻辑帧号）
            channel_idx: 通道索引（0-based）
            expected_channel_count: 期望的通道总数
            known_h: 已知的高度
            known_w: 已知的宽度
        
        Returns:
            np.ndarray: (H, W) 的 2D 图像
        """
        actual_shape = data.shape
        ndim = len(actual_shape)
        
        # --- Step A: 维度定位 (H, W) ---
        h_axis, w_axis, c_axis = -1, -1, -1
        available_axes = list(range(ndim))
        
        # 如果 metadata 提供了 H, W (HighNA 模式)
        if known_h is not None and known_w is not None:
            # 倒序查找 W（从后往前，通常 W 在最后）
            for ax in reversed(available_axes):
                if actual_shape[ax] == known_w:
                    w_axis = ax
                    available_axes.remove(ax)
                    break
            
            # 倒序查找 H (避免和 W 冲突)
            for ax in reversed(available_axes):
                if actual_shape[ax] == known_h:
                    h_axis = ax
                    available_axes.remove(ax)
                    break
        
        # 兜底：最后两维是 H, W
        if h_axis == -1 or w_axis == -1:
            if len(available_axes) >= 2:
                w_axis = available_axes.pop(-1)
                h_axis = available_axes.pop(-1)
            else:
                raise ValueError(
                    f"Shape {actual_shape} too small for H,W extraction "
                    f"(known_h={known_h}, known_w={known_w})"
                )

        # --- Step B: 寻找 C 轴 & 隐式通道判断 ---
        implicit_channel_mode = False
        
        if expected_channel_count > 1:
            found_c = False
            # 尝试寻找显式的 Channel 轴
            for ax in reversed(available_axes):
                if actual_shape[ax] == expected_channel_count:
                    c_axis = ax
                    available_axes.remove(ax)
                    found_c = True
                    break
            
            # 如果没找到显式 C 轴，开启隐式模式
            if not found_c:
                implicit_channel_mode = True
        
        # --- Step C: 计算目标索引 ---
        batch_axes = sorted(available_axes)
        batch_shape = tuple(actual_shape[ax] for ax in batch_axes)
        total_physical_items = int(np.prod(batch_shape)) if batch_shape else 1
        
        if implicit_channel_mode:
            # 隐式模式：实际索引 = 逻辑帧号 * 通道数 + 通道号
            target_linear_idx = frame_idx * expected_channel_count + channel_idx
        else:
            # 显式模式：线性索引就是 frame_idx
            target_linear_idx = frame_idx
        
        if target_linear_idx >= total_physical_items:
            raise IndexError(
                f"Index out of bounds: frame={frame_idx}, ch={channel_idx} "
                f"-> linear={target_linear_idx} >= total={total_physical_items}. "
                f"Shape={actual_shape}, batch_shape={batch_shape}, implicit={implicit_channel_mode}"
            )

        # 将线性索引转换为多维坐标
        if batch_shape:
            multi_idx = np.unravel_index(target_linear_idx, batch_shape)
        else:
            multi_idx = ()
        
        # --- Step D: 构建切片器 ---
        indexer = [slice(None)] * ndim
        
        # 填入 Batch/Frame 坐标
        for i, ax in enumerate(batch_axes):
            indexer[ax] = multi_idx[i]
        
        # 填入 Channel 坐标 (仅在显式模式下)
        if not implicit_channel_mode and c_axis != -1:
            indexer[c_axis] = channel_idx
        
        # --- Step E: 读取并清理形状 ---
        img = data[tuple(indexer)]
        img = np.squeeze(img)
        
        # 验证最终尺寸
        if img.ndim != 2:
            if known_h and known_w and img.size == known_h * known_w:
                img = img.reshape(known_h, known_w)
            else:
                raise ValueError(
                    f"Extracted dims {img.shape} != target {known_h}x{known_w} "
                    f"(frame_idx={frame_idx}, ch={channel_idx}, implicit={implicit_channel_mode})"
                )
        
        return img
    
    # ==================== 归一化层 ====================
    
    def normalize_to_rgb(self, img: np.ndarray) -> np.ndarray:
        """
        归一化并转换为 RGB 格式
        
        HighNA 数据均为灰度图，统一处理：
        - 支持 uint16, uint8, float 类型
        - 归一化到 [0, 1]
        - 复制为 3 通道 RGB
        
        Args:
            img: (H, W) 2D 灰度图像
            
        Returns:
            float32 HWC image (0-1), shape (H, W, 3)
        """
        # 归一化到 0-1
        if img.dtype == np.uint16:
            img = img.astype(np.float32) / 65535.0
        elif img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        elif np.issubdtype(img.dtype, np.floating):
            img = img.astype(np.float32)
            if img.max() > 1.0:
                img = img / img.max()
        else:
            img = img.astype(np.float32) / np.iinfo(img.dtype).max
        
        # 灰度图 (H, W) -> RGB (H, W, 3)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    # ==================== 处理层 ====================
    
    def process(
        self,
        data: np.ndarray,
        frame_idx: int,
        channel_idx: int = 0,
        expected_channel_count: int = 1,
        known_h: Optional[int] = None,
        known_w: Optional[int] = None,
        type_label: str = "standard_small_square"
    ) -> torch.Tensor:
        """
        主处理入口：Volume -> Slice -> Tensor
        
        Args:
            data: 预加载的卷数据 (必须)
            frame_idx: 帧索引
            channel_idx: 通道索引
            expected_channel_count: 期望的通道总数
            known_h: 已知的高度
            known_w: 已知的宽度
            type_label: 类型标签，决定预处理策略
        
        Returns:
            Tensor (1, 3, H, W) 或 List[Tensor] (tile 模式)
        """
        # 1. 从卷中切片
        img = self.slice_frame(
            data, frame_idx, channel_idx,
            expected_channel_count, known_h, known_w
        )
        
        # 2. 归一化并转 RGB
        img = self.normalize_to_rgb(img)
        
        # 3. 预处理为目标尺寸
        target_size = self.target_size
        is_square = "square" in type_label
        
        if is_square:
            return self._process_simple_resize(img, target_size)
        
        if self.ar_strategy == 'crop':
            return self._process_crop(img, target_size)
        elif self.ar_strategy == 'warp':
            return self._process_simple_resize(img, target_size)
        elif self.ar_strategy == 'tile':
            return self._process_tile(img, target_size)
        else:
            return self._process_crop(img, target_size)

    # ==================== 预处理方法 ====================
    
    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """
        转换为 Tensor（保持 minmax 归一化 [0, 1]）
        输入: float32 HWC (0-1)
        输出: Tensor (1, C, H, W) float32 [0, 1]
        """
        img = img.transpose(2, 0, 1)  # HWC -> CHW
        return torch.from_numpy(img).unsqueeze(0).float()

    def _process_simple_resize(self, img: np.ndarray, target_size: int) -> torch.Tensor:
        """直接 resize 到目标尺寸"""
        resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        return self._to_tensor(resized)

    def _process_crop(self, img: np.ndarray, target_size: int) -> torch.Tensor:
        """保持宽高比 resize + 中心裁剪"""
        h, w = img.shape[:2]
        
        # 使用 ceil 确保短边至少等于 target_size
        scale = target_size / min(h, w)
        new_h, new_w = int(np.ceil(h * scale)), int(np.ceil(w * scale))
        new_h = max(new_h, target_size)
        new_w = max(new_w, target_size)
        
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # 中心裁剪
        start_x = max(0, (new_w - target_size) // 2)
        start_y = max(0, (new_h - target_size) // 2)
        cropped = resized[start_y:start_y+target_size, start_x:start_x+target_size]
        return self._to_tensor(cropped)

    def _process_tile(self, img: np.ndarray, target_size: int) -> List[torch.Tensor]:
        """将图像切分成多个 tile"""
        h, w = img.shape[:2]
        
        scale = target_size / min(h, w)
        new_h, new_w = int(np.ceil(h * scale)), int(np.ceil(w * scale))
        new_h = max(new_h, target_size)
        new_w = max(new_w, target_size)
        
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        crops = []
        for y in range(0, new_h, target_size):
            for x in range(0, new_w, target_size):
                patch = np.zeros((target_size, target_size, 3), dtype=np.float32)
                end_y = min(y + target_size, new_h)
                end_x = min(x + target_size, new_w)
                patch[:end_y-y, :end_x-x] = resized[y:end_y, x:end_x]
                crops.append(self._to_tensor(patch))
        
        return crops
