# SemDeDup 去重策略总结

本文档总结针对不同类型图像数据的 SemDeDup 去重策略，包括普通单通道图像、多通道图像（HighNA 和普通多通道）、以及超大图像（Huge）的处理方法。

---

## 目录

1. [核心算法：SemDeDup](#核心算法semdedup)
2. [普通单通道图像去重](#普通单通道图像去重)
3. [HighNA 多通道图像去重](#highna-多通道图像去重)
4. [普通多通道图像去重](#普通多通道图像去重)
5. [Huge 图像去重](#huge-图像去重)
6. [参数配置指南](#参数配置指南)
7. [输出格式说明](#输出格式说明)

---

## 核心算法：SemDeDup

### 算法流程

SemDeDup 是一个基于语义相似度的去重算法，核心流程如下：

1. **K-Means 聚类**：对特征进行聚类，将相似样本分组
2. **聚类内相似度计算**：在每个聚类内计算样本间的余弦相似度
3. **去重决策**：根据相似度阈值（`eps`）标记重复样本
4. **结果提取**：输出保留和移除的样本列表

### 两种算法版本

#### V1（原始 SemDeDup，激进版）
- **特点**：样本 j 与所有索引 < j 的样本比较（不管是否已被移除）
- **逻辑**：使用上三角矩阵，对每列取最大值
- **适用场景**：数据量大、需要更激进去重
- **参数**：`--dedup_version v1`

#### V2（保守版）
- **特点**：样本 j 只与已保留的样本比较
- **逻辑**：顺序遍历，只与已保留样本比较相似度
- **适用场景**：数据量小、需要保留更多样本
- **参数**：`--dedup_version v2`

### 关键参数

- `n_clusters`：K-Means 聚类数（影响聚类粒度）
- `train_ratio`：用于训练 K-Means 的数据比例（0.0-1.0）
- `eps`：相似度阈值（1 - eps 为余弦相似度阈值，eps 越大去重越激进）
- `max_cluster_size`：聚类内最大样本数（超过则采样）

---

## 普通单通道图像去重

### 脚本

`scripts/semdedup/run_semdedup_simple.py`

### 适用场景

- 单通道图像数据
- 已合并的特征文件（`features_*.npy` + `valid_paths_*.txt`）
- 不需要多通道交叉验证的场景

### 使用方法

```bash
python scripts/semdedup/run_semdedup_simple.py \
  --data_path /path/to/merged_features.npy \
  --paths_file /path/to/merged_paths.txt \
  --output_dir ./output/semdedup_simple \
  --n_clusters 10000 \
  --train_ratio 0.05 \
  --eps_list 0.01,0.02,0.03,0.04 \
  --num_gpus 4 \
  --dedup_version v1
```

### 处理流程

1. **加载数据**：使用 `mmap` 模式加载特征文件（避免 OOM）
2. **K-Means 训练**：采样 `train_ratio` 比例的数据训练聚类中心
3. **分配聚类标签**：为所有样本分配聚类 ID
4. **聚类内去重**：
   - 在每个聚类内计算成对相似度矩阵
   - 按到聚类中心的距离排序（保留 hard examples）
   - 根据 `eps` 阈值标记重复样本
5. **提取结果**：输出 `kept_paths_eps{X}.txt` 和 `removed_paths_eps{X}.txt`

### 输出文件

```
output_dir/
├── centroids.npy              # K-Means 聚类中心
├── cluster_ids.npy            # 每个样本的聚类 ID
├── dedup_results.pkl          # 去重结果（内部格式）
├── kept_paths_eps0.01.txt     # 保留的路径（eps=0.01）
├── removed_paths_eps0.01.txt  # 移除的路径（eps=0.01）
├── kept_indices_eps0.01.npy    # 保留的索引（eps=0.01）
└── stats.json                 # 统计信息
```

---

## HighNA 多通道图像去重

### 脚本

`scripts/semdedup/run_semdedup_highna_multichannel.py`

### 适用场景

- HighNA 多通道数据（路径格式：`path#frameK#chN`）
- 需要多通道交叉验证的场景
- 同一 `base_id`（去除 `#chN` 后缀）在不同通道中应保持一致的去重决策

### 核心策略：Split-Map-Reduce

#### Split 阶段：按通道拆分

- 从合并的特征文件中提取每个通道的特征
- 路径格式：`path#frameK#chN` → 按 `#chN` 分组
- 输出：`split/ch{ch}/features_ch{ch}.npy` + `split/ch{ch}/paths_ch{ch}.txt`

#### Map 阶段：各通道独立去重

- 对每个通道调用 `run_semdedup_simple.py`
- 每个通道独立运行 SemDeDup，生成 `removed_paths_eps{X}.txt`
- 输出：`map/out_ch{ch}/removed_paths_eps{X}.txt`

#### Reduce 阶段：交集合并

- **关键规则**：仅当 `base_id` 在所有通道的 `removed` 集合中都出现时，才最终删除
- 计算各通道 `removed` 集合的 `base_id` 交集
- 输出：`reduce/final_removed_base_ids_eps{X}.txt` + `reduce/final_kept_base_ids_eps{X}.txt`

### 使用方法

```bash
python scripts/semdedup/run_semdedup_highna_multichannel.py \
  --data_path /path/to/features_all.npy \
  --paths_file /path/to/paths_all.txt \
  --output_dir ./output_highna_3ch \
  --channel_count 3 \
  --eps_list 0.01,0.02,0.03,0.04 \
  --mode all \
  --semdedup_args "--n_clusters 50000 --train_ratio 0.05 --num_gpus 4 --dedup_version v1"
```

### 分阶段运行

```bash
# 1. 只拆分
--mode split

# 2. 只运行 Map（复用 split 产物）
--mode map

# 3. 只运行 Reduce（交集）
--mode reduce
```

### 输出结构

```
output_dir/
├── split/
│   ├── ch0/
│   │   ├── features_ch0.npy
│   │   └── paths_ch0.txt
│   └── ch1/...
├── map/
│   ├── out_ch0/
│   │   ├── removed_paths_eps0.01.txt
│   │   └── ...
│   └── out_ch1/...
└── reduce/
    ├── final_removed_base_ids_eps0.01.txt
    ├── final_kept_base_ids_eps0.01.txt
    └── final_stats_eps0.01.json
```

### 关键语义

- **`base_id` 定义**：去除通道后缀后的 ID
  - 例：`a/b/c.tif#frame10#ch2` → `a/b/c.tif#frame10`
- **最终删除规则**：全票否决（所有通道都判删才最终删）

---

## 普通多通道图像去重

### 脚本

`scripts/semdedup/run_semdedup_multichannel_from_shards.py`

### 适用场景

- 普通多通道图像（路径格式：`path#chN`，无 `#frame`）
- 从特征提取的 shard 文件直接处理（`features_*.npy` + `valid_paths_*.txt`）
- 需要按 `total_ch`（总通道数）分组处理，不同组使用不同参数

### 核心策略：Split-Map-Reduce（按 total_ch 分组）

#### Split 阶段：收集并合并特征对

- 扫描 `source_dir` 下的所有 `features_*.npy` 和 `valid_paths_*.txt`
- 按文件名解析 `total_ch` 和 `target_ch`（正则：`task_(?:huge_)?(\d+)CH_target(\d+)_`）
- 将同一 `(total_ch, target_ch)` 的特征文件合并
- 输出：`split/{total_ch}ch/target_ch{target_ch}/features_{total_ch}ch_target{target_ch}.npy`

#### Map 阶段：各通道独立去重（支持按 total_ch 配置参数）

- 对每个 `(total_ch, target_ch)` 组合调用 `run_semdedup_simple.py`
- **关键特性**：支持通过 JSON 文件为不同 `total_ch` 配置不同参数
- 输出：`map/{total_ch}ch/target_ch{target_ch}/removed_paths_eps{X}.txt`

#### Reduce 阶段：交集合并（按 total_ch 分组）

- 对每个 `total_ch` 组内的所有 `target_ch` 的 `removed` 集合求交集
- 输出：`reduce/{total_ch}ch/final_removed_base_ids_eps{X}.txt`

### 使用方法

```bash
python scripts/semdedup/run_semdedup_multichannel_from_shards.py \
  --source_dir /mnt/huawei_deepcad/siglip2_features_highNA_multi_ch \
  --output_dir ./output_multich \
  --eps_list 0.01,0.02,0.03,0.04 \
  --semdedup_args_by_total_ch_file multich_params_by_total_ch.auto.json \
  --only_total_ch 2,4,5 \
  --mode all
```

### 参数配置文件格式

`multich_params_by_total_ch.auto.json`：

```json
{
  "2": "--n_clusters 9000 --train_ratio 0.6 --num_gpus 1 --dedup_version v1",
  "4": "--n_clusters 6000 --train_ratio 0.6 --num_gpus 1 --dedup_version v1",
  "5": "--n_clusters 4000 --train_ratio 0.6 --num_gpus 1 --dedup_version v1",
  "default": "--n_clusters 1500 --train_ratio 0.6 --num_gpus 1 --dedup_version v1"
}
```

### 输出结构

```
output_dir/
├── split_manifest.json
├── split/
│   ├── 2ch/
│   │   └── target_ch0/
│   │       ├── features_2ch_target0.npy
│   │       └── paths_2ch_target0.txt
│   └── 4ch/...
├── map/
│   ├── 2ch/
│   │   └── target_ch0/
│   │       └── removed_paths_eps0.01.txt
│   └── 4ch/...
└── reduce/
    ├── 2ch/
    │   ├── final_removed_base_ids_eps0.01.txt
    │   └── final_stats_eps0.01.json
    └── 4ch/...
```

---

## Huge 图像去重

### 特点

- **特征提取方式**：Huge 图像在特征提取时会被切分成多个 patch，然后对 patch 特征取平均得到整图特征
- **参数配置**：使用专门的参数配置文件 `multich_params_by_total_ch.huge.auto.json`
- **参数特点**：
  - `train_ratio` 通常设为 `1.0`（使用全部数据训练 K-Means）
  - `n_clusters` 相对较小（因为样本数通常较少）

### 参数配置示例

`multich_params_by_total_ch.huge.auto.json`：

```json
{
  "1": "--n_clusters 500 --train_ratio 1 --num_gpus 1 --dedup_version v1",
  "3": "--n_clusters 2000 --train_ratio 1 --num_gpus 1 --dedup_version v1",
  "default": "--n_clusters 100 --train_ratio 0.6 --num_gpus 1 --dedup_version v1"
}
```

### 使用方法

```bash
# 对于 huge 多通道数据，使用专门的参数文件
python scripts/semdedup/run_semdedup_multichannel_from_shards.py \
  --source_dir /mnt/huawei_deepcad/siglip2_features_highNA_huge \
  --output_dir ./output_huge_multich \
  --eps_list 0.01,0.02,0.03,0.04 \
  --semdedup_args_by_total_ch_file multich_params_by_total_ch.huge.auto.json \
  --mode all
```

### 与普通多通道的区别

| 特性 | 普通多通道 | Huge 多通道 |
|------|-----------|------------|
| 特征提取 | 直接提取整图特征 | Patch 平均特征 |
| `train_ratio` | 0.6 左右 | 1.0（全部数据） |
| `n_clusters` | 较大（数千） | 较小（数百） |
| 参数文件 | `multich_params_by_total_ch.auto.json` | `multich_params_by_total_ch.huge.auto.json` |

---

## 参数配置指南

### 如何选择 `n_clusters`

| 数据规模 | 推荐 `n_clusters` | 说明 |
|---------|-------------------|------|
| < 1万 | 300-1000 | 小数据集，聚类数不宜过多 |
| 1-10万 | 1000-5000 | 中等数据集 |
| 10-100万 | 5000-30000 | 大数据集 |
| > 100万 | 30000-60000 | 超大数据集 |

### 如何选择 `train_ratio`

| 数据规模 | 推荐 `train_ratio` | 说明 |
|---------|-------------------|------|
| < 1万 | 0.8-1.0 | 小数据集，使用更多数据训练 |
| 1-10万 | 0.5-0.8 | 中等数据集 |
| 10-100万 | 0.05-0.2 | 大数据集，采样训练即可 |
| > 100万 | 0.02-0.05 | 超大数据集，少量采样即可 |

### 如何选择 `eps`

| 去重强度 | `eps` 范围 | 说明 |
|---------|-----------|------|
| 保守 | 0.01-0.02 | 只移除高度相似的样本 |
| 中等 | 0.03-0.05 | 平衡去重率和数据保留 |
| 激进 | 0.1-0.2 | 更激进去重，保留更多多样性 |

### 如何选择 `dedup_version`

- **V1（激进）**：适合数据量大、需要更激进去重的场景
- **V2（保守）**：适合数据量小、需要保留更多样本的场景

---

## 输出格式说明

### 单通道去重输出

```
kept_paths_eps{X}.txt          # 保留的路径（一行一个）
removed_paths_eps{X}.txt       # 移除的路径（一行一个）
kept_indices_eps{X}.npy        # 保留的索引（NumPy 数组）
stats.json                     # 统计信息（JSON）
```

### 多通道去重输出

#### HighNA 多通道

```
reduce/
├── final_kept_base_ids_eps{X}.txt      # 最终保留的 base_id（去除 #chN）
├── final_removed_base_ids_eps{X}.txt    # 最终移除的 base_id
└── final_stats_eps{X}.json             # 统计信息
```

#### 普通多通道

```
reduce/
├── {total_ch}ch/
│   ├── final_removed_base_ids_eps{X}.txt
│   └── final_stats_eps{X}.json
```

### 统计信息格式

```json
{
  "eps": 0.01,
  "total_samples": 1000000,
  "removed": 50000,
  "kept": 950000,
  "ratio": 0.05
}
```

---

## 总结

### 选择策略

| 数据类型 | 脚本 | 关键特性 |
|---------|------|---------|
| 单通道 | `run_semdedup_simple.py` | 直接去重，无需交叉验证 |
| HighNA 多通道 | `run_semdedup_highna_multichannel.py` | Split-Map-Reduce，全票否决 |
| 普通多通道 | `run_semdedup_multichannel_from_shards.py` | 按 total_ch 分组，支持参数配置 |
| Huge 图像 | `run_semdedup_multichannel_from_shards.py` + huge 参数文件 | `train_ratio=1.0`，较小 `n_clusters` |

### 核心原则

1. **多通道交叉验证**：多通道数据必须使用 Split-Map-Reduce 模式，确保不同通道的一致性
2. **参数自适应**：不同规模的数据应使用不同的 `n_clusters` 和 `train_ratio`
3. **物理隔离**：不同 `total_ch` 的数据应分开处理，使用不同参数
4. **全票否决**：多通道去重采用交集策略，只有所有通道都判删才最终删除

---

## 相关文档

- [HighNA 多通道流水线文档](HIGHNA_MULTICHANNEL_PIPELINE.md)
- [特征提取 HighNA 多通道处理总结](../../feature_extraction_highNA/MULTI_CHANNEL_HANDLING_SUMMARY.md)



