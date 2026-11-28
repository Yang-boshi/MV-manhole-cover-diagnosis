"""
Count Anything — 批量检测脚本（支持滑动窗口 + 跨子图一致性检验）

用法:
  conda activate jing-gai
  python count_anything/test.py <图片文件夹> [--thresh 0.6] [--sliding] [选项...]

滑动窗口模式 (--sliding):
  将大图切分为重叠子图分别检测，然后合并结果，过滤规则：
  - 边缘区域: 被 >=1 个子图检测到即保留
  - 内部区域: 被 >=2 个子图检测到才保留
  - 高置信度救援: 单子图检测但 score >= 0.9 仍保留

输出:
  <图片文件夹>/count_anything_output/ 目录下保存带检测框的图片和质心CSV
"""

import os
import sys
import argparse
import csv
import math
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from count_anything.model_builder import build_count_anything_model
from sam3.model.sam3_image_processor import Sam3Processor

RESOLUTION = 1008
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TEXT_PROMPT = "manhole cover"


def generate_starts(full_len, tile, overlap):
    """生成覆盖全图的 tile 起始位置，保证最后一个 tile 对齐图像边缘。"""
    if full_len <= tile:
        return [0]
    stride = int(tile * (1 - overlap))
    starts = list(range(0, full_len - tile + 1, stride))
    last = full_len - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def sliding_window_detect(processor, pil_img, prompt, tile_size, overlap, per_tile_thresh):
    """在重叠子图上分别检测，返回全局坐标系下的全部检测结果。"""
    W, H = pil_img.size
    ys = generate_starts(H, tile_size, overlap)
    xs = generate_starts(W, tile_size, overlap)

    processor.confidence_threshold = per_tile_thresh
    all_detections = []

    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            tile = pil_img.crop((x, y, x + tile_size, y + tile_size))
            try:
                state = processor.set_image(tile, state={})
                state = processor.set_text_prompt(prompt, state)
                boxes = state["boxes"]
                scores = state["scores"]
            except Exception as e:
                print(f"    [WARN] tile ({x},{y}) 推理失败: {e}")
                continue

            tile_id = yi * len(xs) + xi
            for i in range(len(scores)):
                bx = boxes[i]
                cx = (bx[0].item() + bx[2].item()) / 2 + x
                cy = (bx[1].item() + bx[3].item()) / 2 + y
                all_detections.append({
                    "cx": cx, "cy": cy,
                    "x1": bx[0].item() + x, "y1": bx[1].item() + y,
                    "x2": bx[2].item() + x, "y2": bx[3].item() + y,
                    "score": scores[i].item(),
                    "tile_id": tile_id,
                    "tile_x": x, "tile_y": y,
                })

    return all_detections


def cross_tile_filter(detections, W, H, tile_size, overlap=0.3,
                      cross_tile_min=2, high_score_threshold=0.9,
                      merge_distance=100, edge_margin_ratio=0.5):
    """
    跨子图一致性检验 + 高置信度救援。

    1. 基于质心距离贪心聚类（同一物理目标在不同子图上的检测被聚为一类）
    2. 对每个聚类:
       - 统计覆盖该目标的独立子图数 n_j
       - 边缘区域: n_j >= 1 → 保留
       - 内部区域: n_j >= cross_tile_min → 保留
       - 救援: n_j < cross_tile_min 但 max_score >= high_score_threshold → 保留
       - 否则: 丢弃
    """
    if not detections:
        return []

    dets = sorted(detections, key=lambda d: d["score"], reverse=True)
    used = [False] * len(dets)
    clusters = []

    for i, d in enumerate(dets):
        if used[i]:
            continue
        cluster = [d]
        used[i] = True
        for j in range(i + 1, len(dets)):
            if used[j]:
                continue
            dist = math.hypot(d["cx"] - dets[j]["cx"], d["cy"] - dets[j]["cy"])
            if dist <= merge_distance:
                cluster.append(dets[j])
                used[j] = True
        clusters.append(cluster)

    edge_margin = tile_size * edge_margin_ratio
    results = []

    for cluster in clusters:
        unique_tiles = set(d["tile_id"] for d in cluster)
        n_j = len(unique_tiles)
        max_score = max(d["score"] for d in cluster)

        # 按 score 加权平均中心
        w_sum = sum(d["score"] for d in cluster)
        cx = sum(d["cx"] * d["score"] for d in cluster) / w_sum
        cy = sum(d["cy"] * d["score"] for d in cluster) / w_sum

        # 取最高分的 box 作为代表框
        best = max(cluster, key=lambda d: d["score"])

        # 边缘判断
        is_edge = (cx < edge_margin or cx > W - edge_margin or
                   cy < edge_margin or cy > H - edge_margin)

        if is_edge:
            keep = (n_j >= 1)
        elif n_j >= cross_tile_min:
            keep = True
        elif max_score >= high_score_threshold:
            keep = True
        else:
            keep = False

        if keep:
            results.append({
                "cx": cx, "cy": cy,
                "x1": best["x1"], "y1": best["y1"],
                "x2": best["x2"], "y2": best["y2"],
                "score": max_score,
                "n_tiles": n_j,
                "is_edge": is_edge,
                "rescued": n_j < cross_tile_min and max_score >= high_score_threshold,
            })

    return results


def full_image_detect(processor, pil_img, prompt, threshold):
    """全图检测模式（原始方法）。"""
    processor.confidence_threshold = threshold
    state = processor.set_image(pil_img, state={})
    state = processor.set_text_prompt(prompt, state)
    boxes = state["boxes"]
    scores = state["scores"]

    results = []
    for i in range(len(scores)):
        bx = boxes[i]
        cx = (bx[0].item() + bx[2].item()) / 2
        cy = (bx[1].item() + bx[3].item()) / 2
        results.append({
            "cx": cx, "cy": cy,
            "x1": bx[0].item(), "y1": bx[1].item(),
            "x2": bx[2].item(), "y2": bx[3].item(),
            "score": scores[i].item(),
            "n_tiles": 1,
            "is_edge": False,
            "rescued": False,
        })
    return results


def draw_boxes(pil_img, results):
    """在图像上绘制所有检测框。"""
    vis = pil_img.copy()
    draw = ImageDraw.Draw(vis)
    for r in results:
        color = (0, 255, 0) if not r.get("rescued") else (255, 165, 0)
        draw.rectangle([r["x1"], r["y1"], r["x2"], r["y2"]], outline=color, width=4)
        label = f"{r['score']:.2f}"
        if r.get("n_tiles", 1) > 1:
            label += f" x{r['n_tiles']}"
        if r.get("rescued"):
            label += " rescue"
        draw.text((r["x1"], r["y1"] - 12), label, fill=color)
    return vis


def main():
    parser = argparse.ArgumentParser(description="Count Anything 批量检测")
    parser.add_argument("input_dir", help="图片文件夹路径")
    parser.add_argument("--thresh", type=float, default=0.7, help="置信度阈值 (默认: 0.6)")
    parser.add_argument("--prompt", type=str, default=TEXT_PROMPT, help="文本提示词")
    parser.add_argument("--sliding", action="store_true", help="启用滑动窗口 + 跨子图一致性检验")
    parser.add_argument("--tile-size", type=int, default=1200, help="滑动窗口尺寸 (默认: 1008)")
    parser.add_argument("--overlap", type=float, default=0.4, help="滑动窗口重叠率 (默认: 0.3)")
    parser.add_argument("--per-tile-thresh", type=float, default=0.6,
                        help="单子图检测阈值 (默认: 0.3, 仅滑动窗口模式)")
    parser.add_argument("--cross-tile-min", type=int, default=2,
                        help="内部区域最少子图观测数 (默认: 2)")
    parser.add_argument("--high-score", type=float, default=0.8,
                        help="高置信度救援阈值 (默认: 0.8)")
    parser.add_argument("--merge-dist", type=float, default=100,
                        help="子图间目标合并距离/像素 (默认: 100)")
    parser.add_argument("--edge-margin", type=float, default=0.5,
                        help="边缘区域比例 = margin * tile_size (默认: 0.5)")
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    if not os.path.isdir(input_dir):
        print(f"[ERROR] 文件夹不存在: {input_dir}")
        sys.exit(1)

    output_dir = os.path.join(input_dir, "count_anything_output")
    os.makedirs(output_dir, exist_ok=True)

    image_files = sorted([
        f for f in os.listdir(input_dir)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ])
    if not image_files:
        print(f"[ERROR] 文件夹中未找到图片文件: {input_dir}")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}")
    print(f"[INFO] 输入: {input_dir} ({len(image_files)} 张图片)")
    print(f"[INFO] 阈值: {args.thresh}")
    print(f"[INFO] 提示词: \"{args.prompt}\"")

    if args.sliding:
        print(f"[INFO] 模式: 滑动窗口 (tile={args.tile_size}, overlap={args.overlap})")
        print(f"        per_tile_thresh={args.per_tile_thresh}, "
              f"cross_tile_min={args.cross_tile_min}, "
              f"high_score≥{args.high_score}")
    else:
        print(f"[INFO] 模式: 全图检测")
    print(f"[INFO] 输出: {output_dir}")

    # 加载模型
    print("\n[INFO] 加载 Count Anything 模型...")
    model = build_count_anything_model(
        device=device, eval_mode=True,
        checkpoint_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "checkpoints/count_anything.pt"),
    )
    model.eval()

    processor = Sam3Processor(
        model, resolution=RESOLUTION, device=device,
        confidence_threshold=0.0,  # 由各模式自己控制
    )
    print("[INFO] 模型加载完成。\n")

    csv_data = []

    for img_file in image_files:
        img_path = os.path.join(input_dir, img_file)
        stem = os.path.splitext(img_file)[0]
        print(f"[处理] {stem}")

        pil_img = Image.open(img_path).convert("RGB")
        W, H = pil_img.size

        if args.sliding:
            detections = sliding_window_detect(
                processor, pil_img, args.prompt,
                args.tile_size, args.overlap, args.per_tile_thresh,
            )
            results = cross_tile_filter(
                detections, W, H, args.tile_size, args.overlap,
                cross_tile_min=args.cross_tile_min,
                high_score_threshold=args.high_score,
                merge_distance=args.merge_dist,
                edge_margin_ratio=args.edge_margin,
            )
        else:
            results = full_image_detect(processor, pil_img, args.prompt, args.thresh)

        # 额外分数过滤（对所有模式有效）
        results = [r for r in results if r["score"] >= args.thresh]

        n_det = len(results)
        rescued = sum(1 for r in results if r.get("rescued"))
        avg_tiles = np.mean([r.get("n_tiles", 1) for r in results]) if results else 0
        print(f"  检出: {n_det} 个目标 (阈值≥{args.thresh})", end="")
        if args.sliding:
            print(f", 平均子图数={avg_tiles:.1f}, 救援={rescued}", end="")
        print()

        # 可视化
        vis = draw_boxes(pil_img, results)
        vis_path = os.path.join(output_dir, f"{stem}_detection.jpg")
        vis.save(vis_path)

        # 输出详情
        row = [stem, n_det]
        for r in results:
            print(f"  [{results.index(r)}] score={r['score']:.3f}  "
                  f"center=({r['cx']:.0f},{r['cy']:.0f})  "
                  f"box=({r['x1']:.0f},{r['y1']:.0f},{r['x2']:.0f},{r['y2']:.0f})"
                  + (f"  tiles={r['n_tiles']}" if args.sliding else "")
                  + ("  [rescue]" if r.get("rescued") else ""))
            row += [f"{r['cx']:.1f}", f"{r['cy']:.1f}", f"{r['score']:.3f}"]
        csv_data.append(row)
        print(f"  可视化: {vis_path}\n")

    # 保存 CSV
    csv_path = os.path.join(output_dir, "centroids.csv")
    max_dets = max((r[1] for r in csv_data), default=0)
    fieldnames = ["stem", "num_detections"]
    for i in range(max_dets):
        fieldnames += [f"cx{i}", f"cy{i}", f"score{i}"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        writer.writerows(csv_data)

    print(f"[DONE] 处理完成: {len(image_files)} 张图片")
    print(f"  可视化图片: {output_dir}/")
    print(f"  质心坐标:   {csv_path}")


if __name__ == "__main__":
    main()
