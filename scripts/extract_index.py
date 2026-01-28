import numpy as np
import os

# --- 配置您的路径 ---
TARGET_SIZE = 10000
DATA_DIR = "/mnt/huawei_deepcad/largedata_npy/ALLMISC_TILE/"
CURATION_DIR = "data/cell_curation_demo/curated_datasets"

# 输入文件路径
INDICES_FILE = os.path.join(CURATION_DIR, f"2r_mul1_10000_balanced_selection.npy") 
ALL_PATHS_FILE = os.path.join(DATA_DIR, "all_cell_paths.txt")
# 输出文件路径
FINAL_CURATED_PATHS = os.path.join(CURATION_DIR, f"final_curated_paths_{TARGET_SIZE}.txt")

# 1. 加载采样的索引
print(f"Loading sampled indices from: {INDICES_FILE}")
sampled_indices = np.load(INDICES_FILE)
sampled_indices_set = set(sampled_indices.tolist())

# 2. 逐行读取所有路径
print(f"Loading all paths from: {ALL_PATHS_FILE}")
with open(ALL_PATHS_FILE, 'r') as f:
    # 使用 enumerate 确保我们知道每一行的原始索引
    all_paths = f.read().splitlines()

# 3. 提取被选中的路径
print("Filtering paths based on sampled indices...")
curated_paths = [path for i, path in enumerate(all_paths) if i in sampled_indices_set]

# 4. 保存最终的精选路径列表
with open(FINAL_CURATED_PATHS, 'w') as f:
    f.write('\n'.join(curated_paths))

print("\n--- Curation Complete ---")
print(f"总精选样本数: {len(curated_paths)}")
print(f"最终精选路径列表已保存至: {FINAL_CURATED_PATHS}")