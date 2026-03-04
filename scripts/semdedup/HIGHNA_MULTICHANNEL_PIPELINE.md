# HighNA 多通道 SemDeDup 流水线（Map-Reduce）

使用脚本：`scripts/semdedup/run_semdedup_highna_multichannel.py`

## 目标

- 按通道拆分：`features_all.npy + paths_all.txt` -> `features_ch*.npy + paths_ch*.txt`
- 每通道独立跑 SemDeDup
- 对每通道 `removed_paths_epsX.txt` 做 base_id 交集，得到最终删除名单

## 约束

- 一次仅处理同一个“总通道数池子”（例如仅 3CH，不跨 2CH/3CH 比较）
- `paths_file` 必须包含通道后缀：`...#frameK#chN`

## 一键运行（推荐）

```bash
python /mnt/huawei_deepcad/ssl-data-curation/scripts/semdedup/run_semdedup_highna_multichannel.py \
  --data_path /path/to/features_all.npy \
  --paths_file /path/to/paths_all.txt \
  --output_dir /path/to/output_highna_3ch \
  --channel_count 3 \
  --eps_list 0.01,0.05,0.1 \
  --mode all \
  --semdedup_args "--n_clusters 50000 --train_ratio 0.05 --num_gpus 4 --dedup_version v2"
```

## 分阶段运行

### 1) 只拆分

```bash
python /mnt/huawei_deepcad/ssl-data-curation/scripts/semdedup/run_semdedup_highna_multichannel.py \
  --data_path /path/to/features_all.npy \
  --paths_file /path/to/paths_all.txt \
  --output_dir /path/to/output_highna_3ch \
  --channel_count 3 \
  --eps_list 0.1 \
  --mode split
```

### 2) 只运行 Map（复用 split 产物）

```bash
python /mnt/huawei_deepcad/ssl-data-curation/scripts/semdedup/run_semdedup_highna_multichannel.py \
  --data_path /path/to/features_all.npy \
  --paths_file /path/to/paths_all.txt \
  --output_dir /path/to/output_highna_3ch \
  --channel_count 3 \
  --eps_list 0.1 \
  --mode map \
  --semdedup_args "--n_clusters 50000 --train_ratio 0.05 --num_gpus 4 --dedup_version v2"
```

### 3) 只运行 Reduce（交集）

```bash
python /mnt/huawei_deepcad/ssl-data-curation/scripts/semdedup/run_semdedup_highna_multichannel.py \
  --data_path /path/to/features_all.npy \
  --paths_file /path/to/paths_all.txt \
  --output_dir /path/to/output_highna_3ch \
  --channel_count 3 \
  --eps_list 0.1 \
  --mode reduce \
  --strict_missing_channel
```

## 输出结构

- `split/`
  - `ch0/features_ch0.npy`, `ch0/paths_ch0.txt`, ...
- `map/`
  - `out_ch0/removed_paths_epsX.txt`, ...
- `reduce/`
  - `final_removed_base_ids_epsX.txt`
  - `final_kept_base_ids_epsX.txt`
  - `final_stats_epsX.json`

## 关键语义

- `base_id` 定义：去除通道后缀后的 ID  
  例：`a/b/c.tif#frame10#ch2` -> `a/b/c.tif#frame10`
- 最终删除规则：仅当该 `base_id` 在所有通道 `removed` 集合中都出现，才会进入 `final_removed_base_ids`

