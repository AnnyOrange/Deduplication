"""SigLIP2 图像预处理器（HighNA 多通道版）。"""
from typing import List, Union

import cv2
import numpy as np
import torch

from geometry import TARGET_SIZE, simple_resize, tile_image
from image_reader import read_image


class ImageProcessor:
    """HighNA 预处理器：读取单通道 -> 尺寸路由 -> 伪 RGB -> Tensor。"""

    LARGE_IMG_THRESH = 5000
    MOSAIC_PATCH = 512
    MOSAIC_MAX_CANDIDATES = 150
    MOSAIC_SAMPLE_STRIDE = 4

    def __init__(self, ar_strategy: str = "crop", target_size: int = TARGET_SIZE):
        """初始化处理器。"""
        self.ar_strategy = ar_strategy
        self.target_size = target_size

    def process(
        self, path: str, type_label: str = "standard_small_square", target_channel: int = 0, total_channels: int = 1
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        执行主处理流程。

        Args:
            path: 图像路径。
            type_label: 分桶标签（保留字段，兼容现有链路）。
            target_channel: 目标通道索引（0-based）。
            total_channels: 该样本总通道数。

        Returns:
            torch.Tensor | List[torch.Tensor]: (1, 3, H, W) 或 tile 列表。
        """
        del type_label  # HighNA 路由仅依赖实际尺寸，保留参数保证兼容。
        image_2d = read_image(path, target_channel=target_channel, total_channels=total_channels)
        routed_2d = self._route_image(image_2d)
        rgb_image = self._to_rgb_float(routed_2d)
        if self.ar_strategy == "tile":
            return tile_image(rgb_image, self.target_size)
        return simple_resize(rgb_image, self.target_size)

    def _route_image(self, image_2d: np.ndarray) -> np.ndarray:
        """按尺寸路由：超大图做信息马赛克，普通图做等比填充。"""
        if max(image_2d.shape) > self.LARGE_IMG_THRESH:
            return self._adaptive_mosaic(image_2d)
        return self._pad_to_square(image_2d)

    def _adaptive_mosaic(self, image_2d: np.ndarray) -> np.ndarray:
        """在超大图中选择信息量最高的 4 个 patch 拼成 2x2。"""
        patch_size = self.MOSAIC_PATCH
        candidates = self._collect_patch_scores(image_2d, patch_size)
        if not candidates:
            return self._pad_to_square(image_2d)
        top_patches = [item[1] for item in sorted(candidates, key=lambda x: x[0], reverse=True)[:4]]
        while len(top_patches) < 4:
            top_patches.append(top_patches[-1].copy())
        top_row = np.concatenate([top_patches[0], top_patches[1]], axis=1)
        bottom_row = np.concatenate([top_patches[2], top_patches[3]], axis=1)
        return np.concatenate([top_row, bottom_row], axis=0)

    def _collect_patch_scores(self, image_2d: np.ndarray, patch_size: int) -> list[tuple[float, np.ndarray]]:
        """收集 patch 方差分数。"""
        image_padded = self._pad_to_min_size(image_2d, patch_size)
        image_h, image_w = image_padded.shape
        sliding_stride = self._get_adaptive_stride(image_h, image_w, patch_size)
        sample_stride = max(1, min(self.MOSAIC_SAMPLE_STRIDE, patch_size // 8))
        y_stop = image_h - patch_size + 1
        x_stop = image_w - patch_size + 1
        patch_items: list[tuple[float, np.ndarray]] = []
        for y_start in range(0, y_stop, sliding_stride):
            for x_start in range(0, x_stop, sliding_stride):
                patch = image_padded[y_start : y_start + patch_size, x_start : x_start + patch_size]
                sampled_patch = patch[::sample_stride, ::sample_stride]
                patch_items.append((float(np.var(sampled_patch)), patch))
        return patch_items

    def _get_adaptive_stride(self, image_h: int, image_w: int, patch_size: int) -> int:
        """根据图像尺寸自适应估计滑窗步长，限制候选 patch 数。"""
        y_range = max(1, image_h - patch_size + 1)
        x_range = max(1, image_w - patch_size + 1)
        target_count = max(1, self.MOSAIC_MAX_CANDIDATES)
        area = y_range * x_range
        stride = int(np.sqrt(area / target_count))
        return max(patch_size, stride)

    def _pad_to_min_size(self, image_2d: np.ndarray, min_size: int) -> np.ndarray:
        """补零到最小边长。"""
        image_h, image_w = image_2d.shape
        if image_h >= min_size and image_w >= min_size:
            return image_2d
        target_h = max(image_h, min_size)
        target_w = max(image_w, min_size)
        padded = np.zeros((target_h, target_w), dtype=image_2d.dtype)
        padded[:image_h, :image_w] = image_2d
        return padded

    def _pad_to_square(self, image_2d: np.ndarray) -> np.ndarray:
        """保持长宽比，补零到正方形。"""
        image_h, image_w = image_2d.shape
        edge = max(image_h, image_w)
        padded = np.zeros((edge, edge), dtype=image_2d.dtype)
        y_start = (edge - image_h) // 2
        x_start = (edge - image_w) // 2
        padded[y_start : y_start + image_h, x_start : x_start + image_w] = image_2d
        return padded

    def _to_rgb_float(self, image_2d: np.ndarray) -> np.ndarray:
        """归一化到 uint8 后扩展为 RGB float32 (H, W, 3)。"""
        image_uint8 = self._safe_normalize_to_uint8(image_2d)
        image_rgb = cv2.cvtColor(image_uint8, cv2.COLOR_GRAY2RGB)
        return image_rgb.astype(np.float32) / 255.0

    def _safe_normalize_to_uint8(self, image_2d: np.ndarray) -> np.ndarray:
        """对医学图像执行稳健 min-max 归一化。"""
        image_float = image_2d.astype(np.float32, copy=False)
        min_value = float(np.min(image_float))
        max_value = float(np.max(image_float))
        if max_value <= min_value:
            return np.zeros_like(image_float, dtype=np.uint8)
        normalized = (image_float - min_value) / (max_value - min_value)
        return np.clip(normalized * 255.0, 0.0, 255.0).astype(np.uint8)
