这是一份为您量身定制的**《Feature Extraction 核心模块重构指南》**。

既然您已经成功运行了 `sharding_multi_channel.py` 并实现了**“任务裂变 (Task Explosion)”**（同一批多通道图片被拆分成了多个标有 `extract_channel_idx` 的独立 JSON Shard），那么您接下来的 `feature_extraction_2` 流水线将变得非常清晰和优雅。

这份文档将指导您如何修改 `feature_extraction_2` 文件夹下的核心代码（如 `main.py`, `processor.py`, `image_reader.py`, `actors.py` 等），以完美融合 **HighNA 通道剥离** 和 **大尺度马赛克 (Adaptive Mosaic)** 技术。

---

# 🧬 特征提取流水线重构指南 (Feature Extraction Refactoring Guide)

## 核心架构概览 (Architecture Overview)

重构后的流水线必须遵循一个**“漏斗式” (Funnel)** 的数据流：无论原始读取的图像有多么复杂（多通道、超大尺寸、高位深），经过 Processor 处理后，必须输出一个极其标准的 `(384, 384, 3)` 的 `uint8` 伪 RGB 张量供 SigLIP2 提取特征。

---

## 步骤一：解析 Shard Meta 数据 (修改 `main.py` 或 `scheduler.py`)

在您的任务调度或分发阶段，当读取一个 JSON Shard 文件时，必须解析出**目标通道指令**，并将其传递给处理节点（Worker/Actor）。

**修改重点：**

* 读取 `shard_data["meta"]` 中的 `extract_channel_idx` 和 `total_channels`。
* 将这个信息打包进每个任务的上下文中（Context / Item Info）。

**代码蓝图 (Blueprint)：**

```python
# 假设在读取 shard json 的逻辑中
with open(shard_json_path, 'r') as f:
    shard_data = json.load(f)

meta = shard_data.get("meta", {})
# 缺省为 0，兼容单通道任务
target_channel_idx = meta.get("extract_channel_idx", 0) 
total_channels = meta.get("total_channels", 1)

for file_path in shard_data["files"]:
    item_task = {
        "path": file_path,
        "target_channel": target_channel_idx, # 必须传递给 Processor
        "total_channels": total_channels
    }
    # 将 item_task 送入队列或分配给 Actor

```

---

## 步骤二：读取与通道剥离 (修改 `image_reader.py` 或 `processor.py`)

这是 **HighNA 方法** 的核心体现：**尽早剥离，只留所需**。

**修改重点：**

* 使用 `tifffile` 或 `cv2` 读取原始图片。
* 如果图片是多通道的（`ndim == 3`），严格根据传入的 `target_channel` 索引进行切片（Slice），丢弃其他通道的数据。
* **输出要求：** 返回一个纯粹的 2D 灰度 Numpy 数组 `(H, W)`。

**代码蓝图 (Blueprint)：**

```python
import tifffile
import cv2

def read_and_slice_channel(file_path, target_channel):
    """读取图片并剥离出目标单通道"""
    # 假设使用 tifffile 读取生物图像
    img_array = tifffile.imread(file_path) 
    
    # 根据维度的不同情况进行处理
    if img_array.ndim == 2:
        # 本身就是单通道
        return img_array
        
    elif img_array.ndim == 3:
        # 可能是 (C, H, W) 或 (H, W, C)
        # 假设常见的 (H, W, C) 排布
        # 您需要根据您数据集的实际排布做 assert 或判断
        h, w, c = img_array.shape
        if c > target_channel:
            return img_array[:, :, target_channel]
        else:
            raise ValueError(f"Channel {target_channel} out of bounds for image with {c} channels.")
            
    else:
        raise ValueError(f"Unsupported image dimensions: {img_array.shape}")

```

---

## 步骤三：尺寸路由与预处理 (修改 `processor.py`)

拿到 `(H, W)` 的单通道 2D 矩阵后，根据图像的尺寸将其路由到不同的处理逻辑中。这是解决超大尺度细胞图特征丢失的关键。

**修改重点：**

* **路由阈值：** 设定 `LARGE_IMG_THRESH = 5000`。
* **分支 A (马赛克)：** $\max(H, W) > 5000$。滑窗 -> 算方差 -> 取 Top4 -> 拼成 $1024 \times 1024$。
* **分支 B (普通处理)：** $\max(H, W) \le 5000$。保持比例缩放，Padding 至正方形。

**代码蓝图 (Blueprint)：**

```python
import numpy as np
import cv2

class MicroscopyProcessor:
    def __init__(self, target_size=384, large_img_thresh=5000):
        self.target_size = target_size
        self.large_img_thresh = large_img_thresh

    def process_2d_image(self, img_2d):
        h, w = img_2d.shape
        
        # 1. 尺寸路由 (Size Routing)
        if max(h, w) > self.large_img_thresh:
            processed_img = self._adaptive_mosaic(img_2d)
        else:
            processed_img = self._pad_and_resize(img_2d)
            
        # 2. 安全归一化 (16-bit to 8-bit)
        norm_img = self._safe_normalize(processed_img)
        
        # 3. 伪装为 RGB 并最终缩放
        # 将 (H, W) 复制 3 份变成 (H, W, 3)
        rgb_img = np.stack([norm_img]*3, axis=-1)
        final_tensor = cv2.resize(rgb_img, (self.target_size, self.target_size), interpolation=cv2.INTER_CUBIC)
        
        return final_tensor

    def _safe_normalize(self, img):
        """医学图像安全归一化"""
        img_float = img.astype(np.float32)
        min_val, max_val = img_float.min(), img_float.max()
        if max_val > min_val:
            img_normalized = (img_float - min_val) / (max_val - min_val) * 255.0
        else:
            img_normalized = np.zeros_like(img_float)
        return img_normalized.astype(np.uint8)

    def _adaptive_mosaic(self, img_2d, patch_size=512):
        """实现我们之前讨论的 Top-4 方差筛选与 2x2 拼图逻辑"""
        # (此处插入之前写过的 create_informative_mosaic 代码)
        # 最终返回一个 1024x1024 的 2D Numpy Array
        pass

    def _pad_and_resize(self, img_2d):
        """实现保持长宽比缩放 + Padding"""
        # ... 
        pass

```

---

## 步骤四：特征产出与标识跟踪 (修改 `actors.py` 或 特征写入逻辑)

为了让下游的 SemDeDup 能够执行 **“多通道严格交集” (Intersection)**，提取出来的特征必须与它的源路径和通道号严格绑定。

**修改重点：**

* 在生成 `valid_paths_{shard}.txt` 时，必须将 `target_channel` 附加在路径末尾。

**代码蓝图 (Blueprint)：**

```python
# 假设在 Actor/Worker 处理完一个 Batch，准备写入磁盘时：

valid_paths = []
for item in batch_items:
    original_path = item["path"]
    target_ch = item["target_channel"]
    
    # 构建包含通道标识的 Unique Key
    # 例如: "/data/img_001.tif#ch2"
    path_with_channel = f"{original_path}#ch{target_ch}"
    valid_paths.append(path_with_channel)

# 将 valid_paths 写入 valid_paths_{shard}.txt
# 将对应的 Tensor 写入 features_{shard}.npy

```

---

## 总结与工程执行顺序

为了顺利完成 `feature_extraction_2` 的更新，建议您按照以下顺序修改文件：

1. **修改 `image_reader.py**`：增加接受 `target_channel` 参数的能力，确保读取器能够返回干净的 2D 灰度矩阵。
2. **重构 `processor.py**`：实现上述的 `MicroscopyProcessor` 类，把路由（Mosaic vs Resize）和归一化（16-bit to 8-bit）逻辑全部封装进去。
3. **更新 `main.py` / `scheduler.py**`：让解析 JSON Shard 的代码读取并向下游传递 `"extract_channel_idx"`。
4. **核对 `actors.py**`：检查特征保存部分，确保写出的 `.txt` 文件中的路径包含了 `#ch{X}` 的后缀。

当这 4 步完成后，您的流水线将完全具备 HighNA 的单通道提取精度，同时拥有处理任意超大尺寸图像的鲁棒性。