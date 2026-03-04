"""
几何变换模块
负责图像的 resize、crop、tile 等几何变换操作
"""
import cv2
import numpy as np
import torch
from typing import List

TARGET_SIZE = 384  # SigLIP2 默认输入尺寸


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """
    转换为 Tensor
    输入: float32 HWC (0-1)
    输出: Tensor (1, C, H, W) float32 [0, 1]
    """
    img = img.transpose(2, 0, 1)  # HWC -> CHW
    return torch.from_numpy(img).unsqueeze(0).float()


def simple_resize(img: np.ndarray, target_size: int) -> torch.Tensor:
    """直接 resize 到目标尺寸（可能变形）"""
    resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    return to_tensor(resized)


def crop_resize(img: np.ndarray, target_size: int) -> torch.Tensor:
    """保持宽高比 resize + 中心裁剪"""
    h, w = img.shape[:2]
    
    scale = target_size / min(h, w)
    new_h, new_w = int(np.ceil(h * scale)), int(np.ceil(w * scale))
    new_h = max(new_h, target_size)
    new_w = max(new_w, target_size)
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    start_x = max(0, (new_w - target_size) // 2)
    start_y = max(0, (new_h - target_size) // 2)
    cropped = resized[start_y:start_y+target_size, start_x:start_x+target_size]
    return to_tensor(cropped)


def tile_image(img: np.ndarray, target_size: int) -> List[torch.Tensor]:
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
            
            h_slice = end_y - y
            w_slice = end_x - x
            
            patch[:h_slice, :w_slice] = resized[y:end_y, x:end_x]
            crops.append(to_tensor(patch))
    
    return crops


def process_huge(img: np.ndarray, target_size: int = TARGET_SIZE) -> List[torch.Tensor]:
    """
    处理超大图像:
    1. 将长边 resize 到中间分辨率（如 1536）
    2. 切成多个 384x384 patches
    """
    INTERMEDIATE_LONG_EDGE = 1536
    PATCH_SIZE = target_size
    MIN_EDGE = PATCH_SIZE
    
    h, w = img.shape[:2]
    
    # 处理极端宽高比
    aspect_ratio = max(h, w) / max(min(h, w), 1)
    if aspect_ratio > 10 or h < MIN_EDGE or w < MIN_EDGE:
        resized = cv2.resize(img, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_CUBIC)
        return [to_tensor(resized)]
    
    scale = INTERMEDIATE_LONG_EDGE / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    if min(new_h, new_w) < PATCH_SIZE:
        scale = PATCH_SIZE / min(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
    
    new_h = max(1, new_h)
    new_w = max(1, new_w)
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    patches = []
    
    if new_h < PATCH_SIZE or new_w < PATCH_SIZE:
        padded = np.zeros((max(new_h, PATCH_SIZE), max(new_w, PATCH_SIZE), 3), dtype=np.float32)
        padded[:new_h, :new_w] = resized
        return [to_tensor(padded[:PATCH_SIZE, :PATCH_SIZE])]

    stride = PATCH_SIZE
    
    for y in range(0, new_h, stride):
        for x in range(0, new_w, stride):
            patch = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.float32)
            
            end_y = min(y + PATCH_SIZE, new_h)
            end_x = min(x + PATCH_SIZE, new_w)
            
            h_slice = end_y - y
            w_slice = end_x - x
            
            patch[:h_slice, :w_slice] = resized[y:end_y, x:end_x]
            patches.append(to_tensor(patch))
            
    return patches

