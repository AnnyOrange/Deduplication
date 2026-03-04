"""
SigLIP2 Feature Extractor Model (HighNA 简化版)
硬编码本地模型路径，移除 HuggingFace 自动下载逻辑
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModel
import numpy as np
import os

# 本地模型路径 (硬编码，确保稳定性)
LOCAL_MODEL_PATH = "/mnt/huawei_deepcad/weights/siglip-so400m-patch14-384"


class FeatureExtractor(nn.Module):
    """SigLIP2 特征提取器"""
    
    def __init__(self, model_name: str = "siglip2", pretrained: str = None, pool: str = "mean"):
        super().__init__()
        self.pool = pool
        self.model_name = model_name.lower()
        
        if self.model_name != "siglip2":
            raise ValueError(f"Only 'siglip2' is supported, got {model_name}")
        
        # 确定模型路径
        if pretrained:
            model_id = pretrained
        else:
            model_id = LOCAL_MODEL_PATH
        
        # 验证本地模型存在
        if not os.path.exists(model_id):
            raise FileNotFoundError(
                f"Model not found at {model_id}. "
                f"Please ensure the model is downloaded to {LOCAL_MODEL_PATH}"
            )
        
        print(f"📦 Loading model from: {model_id}")
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_id, local_files_only=True)
        self.feat_dim = self.model.vision_model.config.hidden_size

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            images: 预处理后的 pixel_values (B, C, H, W) tensor，值域 [0, 1]
            
        Returns:
            归一化后的特征向量 (B, D)
        """
        # 1. [0, 1] tensor → uint8 numpy (processor 需要 uint8 输入)
        images_float32 = images.cpu().float()
        images_np = (images_float32.numpy() * 255).astype(np.uint8)
        
        # 2. (B, C, H, W) → (B, H, W, C)
        images_hwc = np.transpose(images_np, (0, 2, 3, 1))
        
        # 3. 转换为列表
        image_list = [img for img in images_hwc]
        
        # 4. 使用 AutoProcessor 处理（包含 ImageNet normalize）
        inputs = self.processor(images=image_list, return_tensors="pt")
        pixel_values = inputs.pixel_values.to(images.device)
        
        # 5. 转换数据类型
        if images.dtype == torch.float16:
            pixel_values = pixel_values.half()
        elif images.dtype == torch.bfloat16:
            pixel_values = pixel_values.bfloat16()
        
        # 6. 提取特征 - 使用 SigLIP 自带的 Attention Pooling
        outputs = self.model.vision_model(pixel_values=pixel_values)
        feats = outputs.pooler_output  # (B, D)
        
        # L2 归一化
        return F.normalize(feats, dim=-1)


def build_model(name: str = "siglip2", pretrained: str = None, pool: str = "mean"):
    """构建模型的便捷函数"""
    return FeatureExtractor(name, pretrained, pool)
