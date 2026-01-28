from transformers import AutoModel
model = AutoModel.from_pretrained('/mnt/huawei_deepcad/weights/siglip-so400m-patch14-384')
print('=== Vision Model Config ===')
print(f'Hidden size: {model.vision_model.config.hidden_size}')

# 测试输出
import torch
dummy = torch.randn(1, 3, 384, 384)
outputs = model.vision_model(dummy)
print()
print('=== Outputs ===')
for k, v in outputs.items():
    if hasattr(v, 'shape'):
        print(f'{k}: shape={v.shape}')

print()
if 'pooler_output' in outputs:
    print(f'pooler_output shape: {outputs.pooler_output.shape}')