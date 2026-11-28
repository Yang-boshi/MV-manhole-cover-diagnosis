"""
Count Anything — 原始输出调试
直接调用 model.forward_grounding 查看输出 keys 和 shapes
"""

import os
import sys
import torch
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from count_anything.model_builder import build_count_anything_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.data_misc import FindStage

TEST_IMAGE = "/home/syb/data/syb/vscode/jinggai/data/30-5/4x00240.JPG"
RESOLUTION = 1008


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}")

    print("\n[INFO] 加载模型...")
    model = build_count_anything_model(
        device=device,
        eval_mode=True,
        checkpoint_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "checkpoints/count_anything.pt"),
    )
    model.eval()
    print("[INFO] 模型加载完成。\n")

    # 加载图像 & 预处理
    pil_img = Image.open(TEST_IMAGE).convert("RGB")
    from torchvision.transforms import v2
    transform = v2.Compose([
        v2.ToDtype(torch.uint8, scale=True),
        v2.Resize(size=(RESOLUTION, RESOLUTION)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    img_tensor = v2.functional.to_image(pil_img).to(device)
    img_tensor = transform(img_tensor).unsqueeze(0)

    print(f"输入图像张量: {img_tensor.shape}")

    # 步骤 1: forward_image
    backbone_out = model.backbone.forward_image(img_tensor)
    backbone_out["img_batch_all_stages"] = img_tensor
    print(f"\nbackbone_out keys: {list(backbone_out.keys())}")
    for k, v in backbone_out.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.shape}")
        elif isinstance(v, list):
            print(f"  {k}: list of {len(v)} tensors")
            for i, t in enumerate(v):
                print(f"    [{i}]: {t.shape}")
        elif isinstance(v, dict):
            print(f"  {k}: dict with keys {list(v.keys())}")

    # 步骤 2: forward_text
    text_outputs = model.backbone.forward_text(["manhole cover"], device=device)
    backbone_out.update(text_outputs)
    print(f"\nAfter text, backbone_out keys: {list(backbone_out.keys())}")

    # 步骤 3: 准备 find_stage
    find_stage = FindStage(
        img_ids=torch.tensor([0], device=device, dtype=torch.long),
        text_ids=torch.tensor([0], device=device, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )

    # 步骤 4: 创建 dummy geometric prompt
    from sam3.model.geometry_encoders import Prompt
    geometric_prompt = Prompt(
        box_embeddings=torch.zeros(0, 1, 4, device=device),
        box_mask=torch.zeros(1, 0, device=device, dtype=torch.bool),
    )

    # 步骤 5: 调用 forward_grounding
    print("\n[INFO] 调用 model.forward_grounding ...")
    with torch.no_grad():
        outputs = model.forward_grounding(
            backbone_out=backbone_out,
            find_input=find_stage,
            geometric_prompt=geometric_prompt,
            find_target=None,
        )

    print(f"\noutputs keys: {list(outputs.keys())}")
    for k, v in outputs.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.shape}, dtype={v.dtype}")
            if v.numel() < 20:
                print(f"    values: {v}")
        elif isinstance(v, dict):
            print(f"  {k}: dict with keys {list(v.keys())}")
        elif isinstance(v, list):
            print(f"  {k}: list of {len(v)}")

    # 分析 pred_logits
    if "pred_logits" in outputs:
        logits = outputs["pred_logits"]  # [batch, num_queries, 1]
        probs = logits.sigmoid()
        print(f"\npred_logits: {logits.shape}")
        print(f"  values: {logits}")
        print(f"  probs (sigmoid): {probs}")
        print(f"  max prob: {probs.max().item():.6f}")
        print(f"  min prob: {probs.min().item():.6f}")

    if "presence_logit_dec" in outputs:
        presence = outputs["presence_logit_dec"]
        presence_prob = presence.sigmoid()
        print(f"\npresence_logit_dec: {presence.shape}")
        print(f"  probs: {presence_prob}")
        # 组合得分
        final_probs = probs * presence_prob.unsqueeze(1)
        print(f"  final probs (probs * presence): {final_probs}")
        print(f"  max final: {final_probs.max().item():.6f}")
        keep = final_probs > 0.0
        print(f"  num > 0.0: {keep.sum().item()}")


if __name__ == "__main__":
    main()
