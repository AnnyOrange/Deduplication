"""图像读取模块：按目标通道剥离为 2D 灰度数组。"""
import cv2
import numpy as np
import tifffile

cv2.setNumThreads(1)


def _load_raw_array(path: str) -> np.ndarray:
    """读取图像为原始 ndarray。"""
    try:
        return tifffile.imread(path)
    except (ValueError, OSError):
        image_array = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if image_array is None:
            raise ValueError(f"Failed to read image: {path}")
        return image_array


def _find_channel_axis(shape: tuple[int, ...], total_channels: int) -> int:
    """在 shape 中查找与 total_channels 匹配的通道轴。"""
    if total_channels <= 1:
        return -1
    for axis, axis_size in enumerate(shape):
        if axis_size == total_channels:
            return axis
    return -1


def _collapse_non_spatial_axes(image_array: np.ndarray) -> np.ndarray:
    """将高维数组压缩为 2D。"""
    collapsed = image_array
    while collapsed.ndim > 2:
        collapsed = np.max(collapsed, axis=0)
    return collapsed


def _slice_target_channel(
    image_array: np.ndarray, target_channel: int, total_channels: int
) -> np.ndarray:
    """按目标通道切片，返回尽量接近 2D 的数组。"""
    if image_array.ndim == 2:
        return image_array
    channel_axis = _find_channel_axis(image_array.shape, total_channels)
    if channel_axis < 0:
        return _collapse_non_spatial_axes(image_array)
    if target_channel >= image_array.shape[channel_axis]:
        raise ValueError(
            f"target_channel={target_channel} out of bounds for shape={image_array.shape}"
        )
    sliced = np.take(image_array, indices=target_channel, axis=channel_axis)
    if sliced.ndim == 2:
        return sliced
    return _collapse_non_spatial_axes(sliced)


def read_image(path: str, target_channel: int = 0, total_channels: int = 1) -> np.ndarray:
    """
    读取图像并提取目标通道。

    Args:
        path: 图像文件路径。
        target_channel: 需要提取的通道索引（0-based）。
        total_channels: 该任务期望的总通道数。

    Returns:
        np.ndarray: 2D 灰度图，shape 为 (H, W)。
    """
    image_array = _load_raw_array(path)
    image_2d = _slice_target_channel(image_array, target_channel, total_channels)
    if image_2d.ndim != 2:
        raise ValueError(f"Failed to get 2D image from {path}, got shape={image_2d.shape}")
    return image_2d.astype(np.float32, copy=False)

