"""
Count Anything — 检查权重加载的 key 匹配情况
"""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from count_anything.model_builder import build_count_anything_model

device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "checkpoints/count_anything.pt")

# 先读取 checkpoint keys
ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
print(f"Checkpoint type: {type(ckpt)}")
if isinstance(ckpt, dict):
    top_keys = list(ckpt.keys())[:20]
    print(f"Top-level keys (first 20): {top_keys}")
    if "model" in ckpt:
        model_ckpt = ckpt["model"]
        print(f"  'model' keys count: {len(model_ckpt)}")
        model_keys = list(model_ckpt.keys())
        # 显示前 30 个 key
        print(f"  First 30 model keys:")
        for k in model_keys[:30]:
            print(f"    {k}")
        # 检查是否有 detector 前缀
        detector_keys = [k for k in model_keys if "detector" in k]
        print(f"\n  'detector' keys count: {len(detector_keys)}")
        if detector_keys:
            for k in detector_keys[:10]:
                print(f"    {k}")
    if "state_dict" in ckpt:
        sd = ckpt["state_dict"]
        print(f"\n  'state_dict' keys count: {len(sd)}")
        for k in list(sd.keys())[:20]:
            print(f"    {k}")
else:
    print(f"  keys: {list(ckpt.keys())[:20] if hasattr(ckpt, 'keys') else 'N/A'}")

print(f"\n---")

# 加载模型并检查参数状态
model = build_count_anything_model(
    device=device,
    eval_mode=True,
    checkpoint_path=checkpoint_path,
)
model.eval()

# 检查各模块参数是否有 NaN
total_params = 0
nan_params = 0
for name, param in model.named_parameters():
    total_params += param.numel()
    if torch.isnan(param).any():
        nan_params += param.numel()
        # 打印前 10 个有 NaN 的参数名
        if nan_params <= param.numel() * 1:
            print(f"  NaN params: {name}, shape={param.shape}, nan_count={torch.isnan(param).sum().item()}/{param.numel()}")

print(f"\nTotal params: {total_params:,}")
print(f"NaN params: {nan_params:,} ({100*nan_params/total_params:.2f}%)")

# 检查是否有全零模块
zero_params = 0
for name, param in model.named_parameters():
    if (param == 0).all():
        zero_params += param.numel()
        if zero_params <= param.numel():
            print(f"  Zero params: {name}, shape={param.shape}")
print(f"Zero params: {zero_params:,} ({100*zero_params/total_params:.2f}%)")
