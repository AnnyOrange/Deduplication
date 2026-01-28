"""
SigLIP2 单机单卡测试脚本
用于验证模型和 checkpoint 加载是否正常
"""
import argparse
import os
import sys
import torch
import numpy as np
from pathlib import Path

# 添加当前目录到 path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="SigLIP2 Single GPU Demo")
    parser.add_argument("--image_path", type=str, required=True,
                        help="Path to a test image")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use (cuda/cpu)")
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("  SigLIP2 Single GPU Demo")
    print("=" * 60)
    
    # 1. 加载模型
    print("\n📦 Loading model...")
    from model import build_model
    
    model = build_model(
        name="siglip2",
        pool="mean"
    )
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"   Device: {device}")
    
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            print("   Using bfloat16")
            model = model.bfloat16()
            dtype = torch.bfloat16
        else:
            print("   Using float16")
            model = model.half()
            dtype = torch.float16
    else:
        dtype = torch.float32
    
    model = model.to(device)
    model.eval()
    
    print(f"   Feature dim: {model.feat_dim}")
    
    # 2. 加载并处理图像
    print(f"\n🖼️  Loading image: {args.image_path}")
    from processor import ImageProcessor
    
    processor = ImageProcessor(ar_strategy='crop')
    
    if not os.path.exists(args.image_path):
        print(f"   ❌ Image not found: {args.image_path}")
        return
    
    tensor = processor.process(args.image_path, "standard_small_square")
    print(f"   Input shape: {tensor.shape}")
    
    # 3. 提取特征
    print("\n⚡ Extracting features...")
    with torch.no_grad():
        tensor = tensor.to(device, dtype=dtype)
        features = model(tensor)
    
    features_np = features.float().cpu().numpy()
    print(f"   Output shape: {features_np.shape}")
    print(f"   Feature norm: {np.linalg.norm(features_np):.4f}")
    print(f"   Feature min: {features_np.min():.4f}")
    print(f"   Feature max: {features_np.max():.4f}")
    
    # 4. 测试批量处理
    print("\n📊 Testing batch processing...")
    batch_size = 8
    batch = tensor.repeat(batch_size, 1, 1, 1)
    
    with torch.no_grad():
        batch_features = model(batch)
    
    batch_features_np = batch_features.float().cpu().numpy()
    print(f"   Batch input shape: {batch.shape}")
    print(f"   Batch output shape: {batch_features_np.shape}")
    
    # 验证批处理结果一致性
    single_feat = features_np[0]
    batch_feat = batch_features_np[0]
    diff = np.abs(single_feat - batch_feat).max()
    print(f"   Single vs Batch max diff: {diff:.6f}")
    
    # 5. 显存使用
    if device.type == "cuda":
        print("\n💾 GPU Memory Usage:")
        allocated = torch.cuda.memory_allocated(device) / (1024**3)
        reserved = torch.cuda.memory_reserved(device) / (1024**3)
        print(f"   Allocated: {allocated:.2f} GB")
        print(f"   Reserved: {reserved:.2f} GB")
    
    print("\n" + "=" * 60)
    print("✅ Demo completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

