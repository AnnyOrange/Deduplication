# HighNA 多通道特征处理小结

本文总结当前代码中“多通道数据”如何从分片到特征提取被处理，涉及：
- `smart_sharding/sharding_highNA_file.py`
- `feature_extraction_highNA/`（`actors.py`、`prefetch.py`、`processor.py`）

## 1) 分片阶段：先按通道拆开任务

在 `smart_sharding/sharding_highNA_file.py` 中：

- 每条数据库记录包含 `count`（帧数）和 `channel_count`（通道数）。
- 对每条记录执行 `for channel_idx in range(channel_count)`，将同一文件按通道拆成多个逻辑任务。
- 分组键是 `(h, w, channel_count, channel_idx)`，因此不同通道不会落到同一个 group。
- 写 shard 时，每个 item 都带上：
  - `frame_idx`
  - `channel_idx`
  - `expected_channel_count`
  - `original_size`
- 采用 File-Atomic：同一文件在同一通道下的所有帧不会被拆到多个 shard（除非单文件本身超过 shard 上限，会独占一个 shard）。

结论：分片阶段已经显式保留了“这是第几个通道、总共几个通道”的信息，供后续切片使用。

## 2) 提取阶段：按 item 元数据恢复目标通道帧

在 `feature_extraction_highNA/prefetch.py`：

- `process_item()` 读取每个 item 的 `frame_idx/channel_idx/expected_channel_count/original_size`。
- 然后调用 `processor.process(...)`，把这些信息传给切片逻辑。
- 输出 key 会在多通道时附加 `#ch{channel_idx}`，如：`path#frame10#ch1`，用于区分同一路径不同通道。

在 `feature_extraction_highNA/processor.py`（核心）：

- `slice_frame()` 先定位 H/W 轴（优先使用 `original_size`）。
- 若 `expected_channel_count > 1`：
  - 先尝试找**显式 C 轴**（某一维大小等于 `expected_channel_count`）。
  - 若找不到，则进入**隐式通道模式**（假设通道交错在批次/时间维里）。
- 显式 C 轴模式下：使用 `frame_idx` 定位帧，再用 `channel_idx` 选通道。
- 隐式模式下：使用 `target_linear_idx = frame_idx * expected_channel_count + channel_idx` 计算实际索引。
- 最终得到 `(H, W)` 单通道图像，再统一转成 3 通道 RGB 输入 SigLIP2。

结论：提取阶段支持“显式通道维”和“隐式交错通道”两种数据组织方式。

## 3) 模型输入与特征保存

- 当前 HighNA 流程本质是“按通道分别提特征”：
  - 每次 `process()` 只输出一个通道对应的一张 2D 帧（之后复制成 RGB）。
  - 并不是把多通道拼成一个多通道张量直接送模型。
- `actors.py` 将结果保存为：
  - `features_{shard}.npy`
  - `valid_paths_{shard}.txt`（包含 frame/ch 信息）

因此下游可以通过 `valid_paths` 中的 `#frame...#ch...` 回溯到具体通道特征。

## 4) 现状判断（简短）

- 已实现：多通道任务拆分、通道级切片、通道级特征产出与标识。
- 关键依赖：shard 中的 `channel_idx` 和 `expected_channel_count` 元数据正确。
- 当前策略：将每个通道当作独立样本提特征，而不是做通道融合特征。

