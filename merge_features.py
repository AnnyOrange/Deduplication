import numpy as np
import glob
import os

# 您的数据路径
# DATA_DIR = "/mnt/huawei_deepcad/largedata_npy/"
# # 输出文件所在的目录
# DATA_OUT = "/mnt/huawei_deepcad/largedata_npy/ALL_TILE/"
# OUTPUT_FEATURES = os.path.join(DATA_OUT, "all_cell_features.npy")
# OUTPUT_PATHS = os.path.join(DATA_OUT, "all_cell_paths.txt")
DATA_DIR = "/mnt/huawei_deepcad/siglip2_features_slfm/"  # 您的 SLFM 特征产出目录
DATA_OUT = "/mnt/huawei_deepcad/largedata_npy/SLFM_MERGED/"
OUTPUT_FEATURES = os.path.join(DATA_OUT, "slfm_all_features.npy")
OUTPUT_PATHS = os.path.join(DATA_OUT, "slfm_all_paths.txt")
# 确保输出目录存在
os.makedirs(DATA_OUT, exist_ok=True)
print(f"Ensuring output directory exists: {DATA_OUT}")


# 1. 合并特征文件 (.npy)
# 使用 '**' 和 recursive=True 进行递归搜索
npy_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/features_task_*.npy"), recursive=True))
all_features = []

print(f"\nFound {len(npy_files)} feature files across all subdirectories. Starting concatenation...")

for file_path in npy_files:
    # 打印正在处理的文件，方便跟踪
    # print(f"  Loading: {file_path}")
    try:
        # 使用 mmap_mode='r' 避免一次性将所有数据读入内存，可以节省 RAM
        # 但请注意，np.concatenate 最终仍会占用大量内存
        features = np.load(file_path, mmap_mode='r')
        all_features.append(features)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")

if all_features:
    # 垂直堆叠所有特征数组
    print("Concatenating features...")
    final_features = np.concatenate(all_features, axis=0)
    
    # 将最终的特征保存为单个文件
    np.save(OUTPUT_FEATURES, final_features)
    print(f"Successfully saved consolidated features (Shape: {final_features.shape}) to: {OUTPUT_FEATURES}")
else:
    print("No features consolidated.")


# 2. 合并路径文件 (.txt)
# 使用 '**' 和 recursive=True 进行递归搜索
txt_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/valid_paths_task_*.txt"), recursive=True))
print(f"\nFound {len(txt_files)} path files across all subdirectories. Starting consolidation...")

with open(OUTPUT_PATHS, 'w') as outfile:
    for file_path in txt_files:
        # print(f"  Processing paths from: {file_path}")
        with open(file_path, 'r') as infile:
            outfile.write(infile.read())

print(f"Successfully saved consolidated paths to: {OUTPUT_PATHS}")