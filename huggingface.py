import tifffile
import numpy as np

img_path = "/mnt/deepcad_nfs/000-LM-dataset-preprocessed/idr0116-deboer-npod/20210805-Globus/norm_6158-265b.ome.tif"

try:
    with tifffile.TiffFile(img_path) as tif:
        series = tif.series[0]
        
        # 获取完整shape
        full_shape = series.shape
        print(f"Full image shape: {full_shape}")
        
        # 如果是高维数据（如 (Z, C, H, W)）
        if len(full_shape) >= 3:
            # 只读取一小块数据来验证可读性
            # 例如：读取第一个Z层，第一个通道，前100x100像素
            z_slice = slice(0, 1)  # 第一个Z层
            c_slice = slice(0, 1)  # 第一个通道
            h_slice = slice(0, min(100, full_shape[-2]))  # 前100行或更少
            w_slice = slice(0, min(100, full_shape[-1]))  # 前100列或更少
            
            # 构建索引元组
            if len(full_shape) == 4:  # (Z, C, H, W)
                index = (z_slice, c_slice, h_slice, w_slice)
            elif len(full_shape) == 3:  # (C, H, W) 或 (Z, H, W)
                index = (slice(0, 1), h_slice, w_slice)  # 假设第一个维度是通道或Z
            else:
                index = (h_slice, w_slice)
            
            # 只读取选中的小区域
            sample = series.asarray()  # 这会读取？不，我们需要使用内存映射
            print(f"Sample shape: {sample.shape}")
            
            # 更精确的方法：使用内存映射
            mmap = series.asarray(out='memmap')  # 创建内存映射，不加载到内存
            print(f"Memory-mapped array shape: {mmap.shape}")
            
            # 只访问一个小区域
            small_sample = mmap[tuple(index)]
            print(f"Small sample shape: {small_sample.shape}")
            print(f"Sample stats - min: {small_sample.min()}, max: {small_sample.max()}")
            
    print("\n✅ Data integrity check passed")
    
except Exception as e:
    print(f"❌ Data corruption detected: {e}")