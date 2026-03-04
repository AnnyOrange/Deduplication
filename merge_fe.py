import numpy as np
import glob
import os
from tqdm import tqdm

# ================= 配置区 =================
# 修改为您的实际路径
INPUT_DIR = "/mnt/huawei_deepcad/siglip2_features_3ch/"  
OUTPUT_DIR = "/mnt/huawei_deepcad/largedata_npy/or3ch_MERGED/"
OUTPUT_FILENAME = "slfm_all_features.npy"
OUTPUT_PATHS_FILENAME = "slfm_all_paths.txt"
# ========================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_npy_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    out_txt_path = os.path.join(OUTPUT_DIR, OUTPUT_PATHS_FILENAME)

    # 1. 搜集文件
    print(f"Scanning files in {INPUT_DIR}...")
    npy_files = sorted(glob.glob(os.path.join(INPUT_DIR, "**/features_task_*.npy"), recursive=True))
    
    if not npy_files:
        print("❌ No feature files found!")
        return
    print(f"Found {len(npy_files)} files.")

    # 2. 第一轮扫描：计算总形状 (不读取数据，只读 Header)
    print("Step 1/3: Calculating total size...")
    total_samples = 0
    feature_dim = 0
    dtype = None

    for f in tqdm(npy_files, desc="Scanning Metadata"):
        try:
            # mmap_mode='r' 读取后拿到 shape 立刻释放引用，不 append 到列表
            # 这样 Python 的垃圾回收会自动关闭文件句柄
            data = np.load(f, mmap_mode='r')
            if feature_dim == 0:
                feature_dim = data.shape[1]
                dtype = data.dtype
            else:
                assert data.shape[1] == feature_dim, f"Dimension mismatch in {f}"
            
            total_samples += data.shape[0]
            del data # 显式删除引用，确保句柄释放
        except Exception as e:
            print(f"Error reading {f}: {e}")
            return

    print(f"Total Samples: {total_samples}, Dimension: {feature_dim}, Dtype: {dtype}")
    print(f"Estimated Size: {total_samples * feature_dim * dtype.itemsize / 1024**3:.2f} GB")

    # 3. 创建目标文件 (Open Memmap in Write Mode)
    # 这会在磁盘上预分配空间，几乎不占内存
    print(f"Step 2/3: Creating output file at {out_npy_path}...")
    merged_memmap = np.lib.format.open_memmap(
        out_npy_path, 
        mode='w+', 
        dtype=dtype, 
        shape=(total_samples, feature_dim)
    )

    # 4. 第二轮扫描：流式写入数据
    print("Step 3/3: Writing data...")
    current_idx = 0
    
    for f in tqdm(npy_files, desc="Merging"):
        data = np.load(f, mmap_mode='r') # 再次读取
        n = data.shape[0]
        
        # 写入大文件对应的切片位置
        merged_memmap[current_idx : current_idx + n] = data[:]
        
        # 强制将更改刷新到磁盘 (可选，操作系统通常会自动管理)
        # merged_memmap.flush() 
        
        current_idx += n
        del data # 释放句柄

    print("Feature merge complete!")

    # 5. 合并路径文件 (这部分之前代码没问题，但也加上)
    print("Merging path files...")
    txt_files = sorted(glob.glob(os.path.join(INPUT_DIR, "**/valid_paths_task_*.txt"), recursive=True))
    
    with open(out_txt_path, 'w') as outfile:
        for f in tqdm(txt_files, desc="Paths"):
            with open(f, 'r') as infile:
                outfile.write(infile.read()) # 这里的 read() 如果文件很大也要小心，但路径文件一般没问题
    
    print(f"All done! Saved to:\nFeatures: {out_npy_path}\nPaths: {out_txt_path}")

if __name__ == "__main__":
    main()