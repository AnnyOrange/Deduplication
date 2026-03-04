# SigLIP2 分布式特征提取

基于 Ray 的分布式 SigLIP2 特征提取系统，支持多机多卡推理。

## 特性

- 🚀 **分布式推理**: 基于 Ray 的多机多卡分布式架构
- ⚡ **IO 优先**: 多线程预加载图像，最大化 GPU 利用率
- 🔄 **断点续传**: 自动跳过已处理的 shard
- 💾 **显存优化**: 动态 batch size，支持 float16/bfloat16 推理
- 🔧 **灵活配置**: 支持多种长宽比处理策略

## 目录结构

```
feature_extraction/
├── main.py          # 主入口程序
├── actors.py        # Ray Actor 实现
├── processor.py     # 图像预处理器
├── model.py         # SigLIP2 模型定义
├── demo_single_gpu.py  # 单机测试脚本
└── README.md        # 本文件
```

## 环境依赖

```bash
pip install torch torchvision transformers
pip install ray[default] rich
pip install opencv-python numpy
```

## 使用方法

### 1. 启动 Ray 集群

**单机模式:**
```bash
ray start --head --num-gpus=8
```

**多机模式 (主节点):**
```bash
ray start --head --num-gpus=8 --port=6379
```

**多机模式 (工作节点):**
```bash
ray start --address='主节点IP:6379' --num-gpus=8
```

### 2. 运行特征提取

**灰度图（1 通道）提取:**
```bash
cd /mnt/huawei_deepcad/ssl-data-curation/feature_extraction

# 使用默认目录（自动选择 1ch 对应的 shards_task 和 siglip2_features）
python main.py \
    --input_channels 1 \
    --ar_strategy crop \
    --use_prefetch \
    --cpus_per_actor 12 \
    --batch_size 64 \
    --max_actors_per_node 8
```

**RGB 图（3 通道）提取:**
```bash
# 使用默认目录（自动选择 3ch 对应的 shards_task_3ch 和 siglip2_features_3ch）
python main.py \
    --input_channels 3 \
    --ar_strategy crop \
    --use_prefetch \
    --cpus_per_actor 12 \
    --batch_size 64 \
    --max_actors_per_node 8
```

**自定义目录:**
```bash
python main.py \
    --input_channels 1 \
    --input_dir /path/to/json_shards \
    --output_dir /path/to/output \
    --ar_strategy crop \
    --batch_size 32 \
    --use_prefetch \
    --max_actors_per_node 4 \
    --cpus_per_actor 8
```

### 3. 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input_channels` | 输入图像通道数: 1(灰度) 或 3(RGB) | 1 |
| `--input_dir` | JSON shard 文件目录 | 根据 input_channels 自动选择 |
| `--output_dir` | 输出 NPY 文件目录 | 根据 input_channels 自动选择 |
| `--ar_strategy` | 长宽比处理策略: crop/warp/tile | crop |
| `--batch_size` | 推理 batch size | 64 |
| `--use_prefetch` | 启用 IO 预取 | False |
| `--max_actors_per_node` | 每节点最大 Actor 数 | 2 |
| `--cpus_per_actor` | 每 Actor CPU 核数 | 32 |

**默认目录映射:**

| input_channels | input_dir | output_dir |
|----------------|-----------|------------|
| 1 (灰度) | `/mnt/huawei_deepcad/onepb/shards_task` | `/mnt/huawei_deepcad/siglip2_features` |
| 3 (RGB) | `/mnt/huawei_deepcad/onepb/shards_task_3ch` | `/mnt/huawei_deepcad/siglip2_features_3ch` |

### 4. JSON Shard 格式

支持多种格式:

**格式 1: files 列表**
```json
{
    "meta": {"type_label": "standard_small_square"},
    "files": [
        {"path": "/path/to/image1.tiff"},
        {"path": "/path/to/image2.tiff", "meta": {"type_label": "huge_portrait"}}
    ]
}
```

**格式 2: images 列表**
```json
{
    "images": [
        {"path": "/path/to/image1.tiff"},
        {"image_path": "/path/to/image2.tiff"}
    ]
}
```

**格式 3: 纯路径列表**
```json
[
    "/path/to/image1.tiff",
    "/path/to/image2.tiff"
]
```

### 5. 输出格式

每个 shard 生成两个文件:
- `features_{shard_id}.npy`: 特征矩阵 (N, D), float16
- `valid_paths_{shard_id}.txt`: 对应的图像路径

## 单机测试

```bash
python demo_single_gpu.py \
    --image_path /path/to/test_image.tiff \
    --device cuda
```

## 性能优化建议

1. **IO 优先**: 使用 `--use_prefetch` 启用双缓冲预取
2. **Batch Size**: 根据 GPU 显存调整，A100 可用 64-128
3. **CPU 配置**: 确保每个 Actor 有足够的 CPU 核心用于 IO
4. **NFS 优化**: 确保网络文件系统挂载正确，延迟低

## 注意事项

1. 确保所有节点都能访问输入/输出目录 (NFS/共享存储)
2. 确保所有节点都能访问输入数据文件
3. 如果遇到 OOM，减小 `--batch_size` 或 `--max_actors_per_node`

