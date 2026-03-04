# SemDeDup 可视化工具使用指南

这个工具集帮助您：
1. **采样实验数据**：从大规模特征文件中随机采样，用于快速实验
2. **可视化重复对**：找出相似度高的图片对，并保存对比图片供您检阅
3. **确定阈值**：通过观察实际图片对，确定合适的 epsilon 阈值

## 快速开始

### 步骤 1: 采样实验数据

从您的特征提取结果中采样数据：

```bash
python scripts/sample_experiment_data.py \
    --source_dir /mnt/huawei_deepcad/siglip2_features \
    --output_dir /mnt/huawei_deepcad/experiment_data/siglip2_features \
    --max_shards 50 \
    --max_samples 100000 \
    --samples_per_shard 3000
```

**参数说明**：
- `--source_dir`: 特征文件所在目录（包含 `features_*.npy` 和 `valid_paths_*.txt`）
- `--output_dir`: 输出目录
- `--max_shards`: 最多采样多少个 shard（默认 50）
- `--max_samples`: 最多采样多少个样本（默认 100000）
- `--samples_per_shard`: 每个 shard 最多采样多少个样本（默认 3000）

**采样策略**：
1. **第一级（Shard 级别）**：随机选择 `max_shards` 个 shard 文件
2. **第二级（Shard 内采样）**：从每个选中的 shard 中，如果样本数超过 `samples_per_shard`，则随机采样 `samples_per_shard` 个
3. **第三级（最终采样）**：如果所有 shard 的样本总数超过 `max_samples`，则随机采样 `max_samples` 个

这样可以确保：
- 采样更均匀（避免大 shard 占主导）
- 内存使用更可控
- 数据分布更平衡

**输出**：
- `mini_features.npy`: 采样后的特征数组
- `mini_paths.json`: 对应的路径列表（JSON 格式）

### 步骤 2: 可视化重复对

使用不同的 epsilon 阈值测试，找出重复对：

```bash
python scripts/visualize_duplicates.py \
    --features /mnt/huawei_deepcad/experiment_data/siglip2_features/mini_features.npy \
    --paths /mnt/huawei_deepcad/experiment_data/siglip2_features/mini_paths.json \
    --output_dir ./vis_results \
    --epsilon 0.95 \
    --max_examples 100 \
    --exclude_perfect_matches \
    --diverse_sampling
```

**参数说明**：
- `--features`: 特征文件路径
- `--paths`: 路径文件路径
- `--output_dir`: 输出目录
- `--epsilon`: 相似度阈值（0-1），越高越严格（默认 0.95）
- `--max_examples`: 最多保存多少个重复对的图片（默认 100）
- `--min_sim`: 最小相似度（默认：epsilon）。可用于排除完全匹配，例如 `--min_sim 0.99`
- `--exclude_perfect_matches`: 排除相似度为 1.0 的完全匹配（推荐使用）
- `--diverse_sampling`: 使用多样化采样策略，从不同相似度范围采样，而不是只显示最高分
- `--use_gpu`: 使用 GPU 加速（如果可用）

**输出**：
- `duplicates_eps_{epsilon}/`: 包含所有重复对的对比图片
- `distribution_eps_{epsilon}.png`: 相似度分布直方图
- `stats_eps_{epsilon}.json`: 统计信息
- `duplicate_pairs_eps_{epsilon}.json`: 所有重复对的列表

### 步骤 3: 检阅结果

打开 `duplicates_eps_{epsilon}/` 文件夹，查看保存的图片对：

- 文件名格式：`{序号}_sim_{相似度}.jpg`
- 每张图片包含两张并排的图片（左：图片A，右：图片B）

**判断标准**：
- 如果大部分图片对确实是**重复/冗余**的，说明 epsilon 设置合理
- 如果很多图片对只是**相似但不重复**（如不同角度、不同时间点的同一结构），说明 epsilon 太严格，需要降低
- 如果很多图片对**完全不相关**，说明 epsilon 太宽松，需要提高

### 步骤 4: 调整阈值并重新测试

根据检阅结果，尝试不同的 epsilon 值：

```bash
# 测试更严格的阈值（0.98）
python scripts/visualize_duplicates.py \
    --features ./experiment_data/mini_features.npy \
    --paths ./experiment_data/mini_paths.json \
    --output_dir ./vis_results \
    --epsilon 0.98 \
    --max_examples 100

# 测试更宽松的阈值（0.90）
python scripts/visualize_duplicates.py \
    --features ./experiment_data/mini_features.npy \
    --paths ./experiment_data/mini_paths.json \
    --output_dir ./vis_results \
    --epsilon 0.90 \
    --max_examples 100
```

### 一键运行（推荐）

使用集成脚本一键完成采样和可视化：

```bash
python scripts/run_semdedup_visualization.py \
    --mode all \
    --source_dir /mnt/huawei_deepcad/siglip2_features \
    --output_dir ./experiment_data \
    --epsilon 0.95
```

## 完整工作流

### 1. 实验阶段（小规模数据）

```bash
# 采样 10 万样本
python scripts/sample_experiment_data.py \
    --source_dir /mnt/huawei_deepcad/siglip2_features \
    --output_dir ./experiment_data \
    --max_samples 100000

# 测试多个阈值
for eps in 0.90 0.92 0.95 0.98; do
    python scripts/visualize_duplicates.py \
        --features ./experiment_data/mini_features.npy \
        --paths ./experiment_data/mini_paths.json \
        --output_dir ./vis_results_${eps} \
        --epsilon ${eps} \
        --max_examples 200
done
```

### 2. 确定阈值后，运行全量 SemDeDup

确定合适的 epsilon 后，使用完整的 SemDeDup 流程处理全量数据：

```bash
# 参考 SemDeDup/README.md 中的完整流程
# 1. 合并特征（使用 merge_features.py）
# 2. K-Means 聚类
# 3. 运行 SemDeDup（使用确定的 epsilon）
# 4. 提取去重后的数据
```

## 注意事项

1. **内存使用**：
   - 采样阶段：内存占用取决于采样数量
   - 可视化阶段：使用 K-Means 聚类加速，内存占用可控

2. **2P 多帧数据**：
   - 脚本自动处理路径中的 `#frame{idx}` 格式
   - 支持多帧 TIFF 文件的读取

3. **图片格式**：
   - 支持常见图片格式（PNG, JPEG, TIFF）
   - 自动处理灰度图和 RGB 图
   - 自动转换为 RGB 用于显示

4. **性能优化**：
   - 使用 K-Means 聚类将 O(n²) 的相似度计算降低到 O(n log n)
   - 支持 GPU 加速（`--use_gpu`）

## 输出文件说明

### `duplicates_eps_{epsilon}/`
包含所有重复对的对比图片，每张图片：
- 左半部分：图片 A
- 右半部分：图片 B
- 文件名：`{序号}_sim_{相似度}.jpg`

### `distribution_eps_{epsilon}.png`
相似度分布直方图，显示：
- 所有样本对的相似度分布
- 阈值线（红色虚线）
- 平均值和中位数

### `stats_eps_{epsilon}.json`
统计信息：
```json
{
  "total_samples": 100000,
  "epsilon": 0.95,
  "duplicate_pairs_found": 1234,
  "images_saved": 100,
  "estimated_reduction_rate": "1.23%",
  "mean_similarity": 0.85,
  "median_similarity": 0.87
}
```

### `duplicate_pairs_eps_{epsilon}.json`
所有重复对的完整列表，包含：
- `path_a`, `path_b`: 图片路径
- `score`: 相似度分数
- `idx_a`, `idx_b`: 在特征数组中的索引

## 故障排除

1. **图片加载失败**：
   - 检查路径是否正确
   - 确认图片文件存在
   - 对于 2P 数据，确认 frame 索引正确

2. **内存不足**：
   - 减少 `--max_samples`
   - 减少 `--max_shards`
   - 使用更少的 `--n_clusters`

3. **GPU 不可用**：
   - 脚本会自动回退到 CPU
   - CPU 模式较慢但功能完整

## 下一步

确定合适的 epsilon 后，您可以：
1. 运行完整的 SemDeDup 流程处理全量数据
2. 使用 `extract_dedup_data.py` 提取去重后的数据
3. 评估去重效果对模型训练的影响

