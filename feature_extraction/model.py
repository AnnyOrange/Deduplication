"""
SigLIP2 Feature Extractor Model
支持加载微调过的 checkpoint
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModel
import numpy as np
import os

# 本地模型路径
LOCAL_MODEL_PATH = "/mnt/huawei_deepcad/weights/siglip-so400m-patch14-384"


class FeatureExtractor(nn.Module):
    def __init__(self, model_name: str = "siglip2", pretrained: str = None, pool: str = "mean"):
        super().__init__()
        self.pool = pool
        self.model_name = model_name.lower()
        
        if self.model_name == "siglip2":
            # 优先使用本地路径，如果不存在则使用 Hub 路径
            if pretrained:
                model_id = pretrained
            elif os.path.exists(LOCAL_MODEL_PATH):
                model_id = LOCAL_MODEL_PATH
                print(f"📦 Using local model from: {LOCAL_MODEL_PATH}")
            else:
                model_id = "google/siglip-so400m-patch14-384"
                print(f"📦 Local model not found, using Hub: {model_id}")
            
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModel.from_pretrained(model_id)
            self.feat_dim = self.model.vision_model.config.hidden_size
        else:
            raise ValueError(f"Unsupported model {model_name}")

    def _infer_device_dtype(self):
        """
        稳健地推断当前模块所在 device/dtype。
        - 优先用 parameters（包含 transformers 子模块的参数）
        - 其次用 buffers
        - 都没有时回退到 cpu/float32
        """
        for p in self.parameters(recurse=True):
            return p.device, p.dtype
        for b in self.buffers(recurse=True):
            return b.device, b.dtype
        return torch.device("cpu"), torch.float32


    def forward(self, images):
        """
        前向传播
        Args:
            images: 预处理后的 pixel_values (B, C, H, W) tensor，值域 [0, 1]
        Returns:
            归一化后的特征向量 (B, D)
        """
        if self.model_name == "siglip2":
            # ⚠️ 重要：与训练时保持一致！
            # 训练时使用了 AutoProcessor，需要将 [0, 1] 转换为 uint8 后再处理
            # 1. [0, 1] tensor → uint8 numpy
            # 注意：numpy 不支持 bfloat16/float16，需要先转换为 float32
            images_float32 = images.cpu().float()  # 统一转换为 float32，确保兼容性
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
            
            # 6. 提取特征 - 直接使用 SigLIP 自带的 Attention Pooling
            outputs = self.model.vision_model(pixel_values=pixel_values)
            feats = outputs.pooler_output  # (B, D) - 已经是 pooled 的特征
        else:
            raise ValueError(f"Unsupported model {self.model_name}")
        
        # L2归一化（用于余弦相似度/去重）
        return F.normalize(feats, dim=-1)

    def forward_raw(self, images_list, device: torch.device = None, dtype: torch.dtype = None):
        """
        直接处理原始图像列表（PIL.Image 或 numpy array）
        Args:
            images_list: list of PIL.Image 或 numpy array (H, W, C)，值域 [0, 255] uint8
            device: 可选，显式指定 device；不传则从模型参数推断
            dtype: 可选，显式指定 dtype；不传则从模型参数推断
        Returns:
            归一化后的特征向量 (B, D)
        """
        if device is None or dtype is None:
            inferred_device, inferred_dtype = self._infer_device_dtype()
            device = inferred_device if device is None else device
            dtype = inferred_dtype if dtype is None else dtype

        # 直接使用 AutoProcessor 处理原始图像
        inputs = self.processor(images=images_list, return_tensors="pt")
        pixel_values = inputs.pixel_values.to(device=device)
        if dtype == torch.float16:
            pixel_values = pixel_values.half()
        elif dtype == torch.bfloat16:
            pixel_values = pixel_values.bfloat16()
        
        # 直接调用模型 - 使用 SigLIP 自带的 Attention Pooling
        outputs = self.model.vision_model(pixel_values=pixel_values)
        feats = outputs.pooler_output  # (B, D) - 已经是 pooled 的特征

        # L2归一化（用于余弦相似度/去重）
        return F.normalize(feats, dim=-1)


def build_model(name: str = "siglip2", pretrained: str = None, pool: str = "mean"):
    """构建模型的便捷函数"""
    return FeatureExtractor(name, pretrained, pool)

