"""
Count Anything — 快速验证测试
用常见物体 prompt 验证模型能否正常工作
"""

import os
import sys
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from count_anything.model_builder import build_count_anything_model
from sam3.model.sam3_image_processor import Sam3Processor

TEST_IMAGE = "/home/syb/data/syb/vscode/jinggai/data/30-5/4x00240.JPG"
RESOLUTION = 640  # 更低分辨率以减少 VRAM 使用


def test_prompt(processor, pil_img, prompt, threshold=0.0):
    processor.confidence_threshold = threshold
    state = processor.set_image(pil_img, state={})
    state = processor.set_text_prompt(prompt, state)
    boxes = state["boxes"]
    scores = state["scores"]
    return len(scores), scores, boxes


def main():
    import resource
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM before model: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    print("\n[INFO] 加载模型...")
    torch.cuda.empty_cache()
    model = build_count_anything_model(
        device=device,
        eval_mode=True,
        checkpoint_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "checkpoints/count_anything.pt"),
    )
    model.eval()
    print(f"  VRAM after model: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    processor = Sam3Processor(model, resolution=RESOLUTION, device=device, confidence_threshold=0.0)
    print("[INFO] 模型加载完成。\n")

    # 加载测试图
    pil_img = Image.open(TEST_IMAGE).convert("RGB")
    orig_w, orig_h = pil_img.size
    print(f"[图像] {orig_w} x {orig_h}\n")

    # 测试多个 prompt
    prompts = [
        "manhole cover",
        "car",
        "person",
        "traffic light",
        "tree",
        "road",
        "building",
    ]

    for prompt in prompts:
        torch.cuda.empty_cache()
        try:
            n, scores, _ = test_prompt(processor, pil_img, prompt)
            max_sc = float(scores.max()) if n > 0 else 0.0
            print(f"  '{prompt:20s}': {n:4d} dets, max score={max_sc:.4f}")
        except Exception as e:
            print(f"  '{prompt:20s}': ERROR - {e}")
        print(f"    VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    print("\n[DONE]")


if __name__ == "__main__":
    main()
