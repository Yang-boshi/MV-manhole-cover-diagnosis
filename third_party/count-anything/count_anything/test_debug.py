"""
Count Anything — 井盖检测调试脚本

用法:
  conda activate jing-gai
  cd /home/syb/data/syb/vscode/jinggai/count-anything
  python count_anything/test_debug.py

输出:
  test_output/ 目录下保存可视化结果
"""

import os
import sys
import torch
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from count_anything.model_builder import build_count_anything_model
from sam3.model.sam3_image_processor import Sam3Processor

TEST_IMAGE = "/home/syb/data/syb/vscode/jinggai/data/30-5/4x00240.JPG"
TEST_PROMPTS = [
    "manhole cover",
    "round metal cover on road",
    "manhole",
    "sewer cover",
    "drain cover",
    "a circular manhole cover",
]

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "test_output")
RESOLUTION = 1008


def draw_boxes(pil_img, boxes, scores, threshold=0.0):
    vis = pil_img.copy()
    draw = ImageDraw.Draw(vis)
    for i in range(len(boxes)):
        sc = float(scores[i])
        if sc < threshold:
            continue
        x1, y1, x2, y2 = boxes[i].tolist()
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=4)
        draw.text((x1, y1 - 12), f"{sc:.3f}", fill=(0, 255, 0))
    return vis


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    print("\n[INFO] 加载 Count Anything 模型...")
    model = build_count_anything_model(
        device=device,
        eval_mode=True,
        checkpoint_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "checkpoints/count_anything.pt"),
    )
    model.eval()
    print("[INFO] 模型加载完成。\n")

    # 加载测试图
    pil_img = Image.open(TEST_IMAGE).convert("RGB")
    orig_w, orig_h = pil_img.size
    print(f"[图像] {TEST_IMAGE}  {orig_w} x {orig_h}\n")

    # 先用低阈值跑一次，打印所有 score 分布
    processor_debug = Sam3Processor(
        model, resolution=RESOLUTION, device=device, confidence_threshold=0.0
    )
    state = processor_debug.set_image(pil_img, state={})
    state = processor_debug.set_text_prompt(TEST_PROMPTS[0], state)
    boxes = state["boxes"]
    scores = state["scores"]

    print(f"[Prompt: '{TEST_PROMPTS[0]}']")
    n_det = len(scores)
    print(f"  检出 (th=0.0): {n_det} 个目标")
    if n_det > 0:
        print(f"  Scores range: {float(scores.min()):.4f} ~ {float(scores.max()):.4f}")
        print(f"  Scores mean:  {float(scores.mean()):.4f}")
        # 大于0.1的
        above_01 = (scores > 0.1).sum().item()
        print(f"  大于 0.1: {above_01}/{n_det}")
        above_05 = (scores > 0.5).sum().item()
        print(f"  大于 0.5: {above_05}/{n_det}")
        # 打印前20个得分
        sorted_idx = scores.argsort(descending=True)
        print(f"  最高得分:")
        for i in range(min(20, n_det)):
            idx = sorted_idx[i]
            x1, y1, x2, y2 = boxes[idx].tolist()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            print(f"    [{i}] score={float(scores[idx]):.4f}  "
                  f"box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})  center=({cx:.0f},{cy:.0f})")

        # 保存所有检测结果的可视化
        vis = draw_boxes(pil_img, boxes, scores, threshold=0.0)
        out_path = os.path.join(OUTPUT_DIR, "debug_all_detections.jpg")
        vis.save(out_path)
        print(f"  全检测可视化: {out_path}")
    else:
        print("  无检测结果！")

    # 尝试不同的 prompt
    print(f"\n--- 尝试不同 Prompt ---")
    for prompt in TEST_PROMPTS:
        state = processor_debug.set_image(pil_img, state={})
        processor_debug.confidence_threshold = 0.0
        state = processor_debug.set_text_prompt(prompt, state)
        boxes = state["boxes"]
        scores = state["scores"]
        n = len(scores)
        if n > 0:
            print(f"  '{prompt}': {n} dets, max score={float(scores.max()):.4f}")
        else:
            print(f"  '{prompt}': 0 dets")

    print("\n[DONE]")


if __name__ == "__main__":
    main()
