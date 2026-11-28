"""
Count Anything vs GT 定量对比
"""

import os
import sys
import json
import torch
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from count_anything.model_builder import build_count_anything_model
from sam3.model.sam3_image_processor import Sam3Processor

TEST_DIR = "/home/syb/data/syb/vscode/jinggai/data/30-5"
GT_FILE = os.path.join(TEST_DIR, "gt_annotations_30m.json")
RESOLUTION = 1008
CONFIDENCE_THRESHOLD = 0.3
IOU_THRESHOLD = 0.3  # box IoU threshold for matching
DIST_THRESHOLD = 100  # center distance threshold (pixels) for matching

# 帧文件名 → 对应 GT entries 的索引
# 从 GT 文件看，偶数 entry 有标注，奇数 entry 为空
FRAME_GT_ENTRY = {
    "4x00240": 0,
    "4x00241": 2,
    "4x00242": 4,
}


def box_center(box):
    """box: [x1, y1, x2, y2]"""
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}")

    # 加载模型
    print("[INFO] 加载 Count Anything...")
    model = build_count_anything_model(
        device=device,
        eval_mode=True,
        checkpoint_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "checkpoints/count_anything.pt"),
    )
    model.eval()

    processor = Sam3Processor(
        model, resolution=RESOLUTION, device=device, confidence_threshold=CONFIDENCE_THRESHOLD,
    )
    print("[INFO] 加载完成\n")

    # 加载 GT
    with open(GT_FILE) as f:
        gt_data = json.load(f)

    total_tp, total_fp, total_fn = 0, 0, 0
    all_results = {}

    for stem, entry_idx in FRAME_GT_ENTRY.items():
        img_path = os.path.join(TEST_DIR, f"{stem}.JPG")
        gt_entry = gt_data["frames"][entry_idx]
        gt_anns = gt_entry["annotations"]

        # GT centers
        gt_centers = np.array([[a["cx"], a["cy"]] for a in gt_anns])
        n_gt = len(gt_centers)

        # Count Anything 推理
        pil_img = Image.open(img_path).convert("RGB")
        state = processor.set_image(pil_img, state={})
        state = processor.set_text_prompt("manhole cover", state)
        det_boxes = state["boxes"].cpu().numpy()
        det_scores = state["scores"].cpu().numpy()
        n_det = len(det_boxes)

        # 计算检测框中心
        det_centers = np.array([box_center(b) for b in det_boxes])

        # 贪心匹配
        matched_gt = set()
        matched_det = set()
        if n_gt > 0 and n_det > 0:
            # 距离矩阵
            dists = np.linalg.norm(
                det_centers[:, np.newaxis, :] - gt_centers[np.newaxis, :, :],
                axis=2,
            )
            # 按距离升序遍历
            pairs = []
            for i in range(n_det):
                for j in range(n_gt):
                    pairs.append((dists[i, j], i, j))
            sorted_pairs = sorted(pairs, key=lambda x: x[0])
            for dist, di, gj in sorted_pairs:
                if dist > DIST_THRESHOLD:
                    break
                if di in matched_det or gj in matched_gt:
                    continue
                matched_det.add(di)
                matched_gt.add(gj)

        tp = len(matched_gt)
        fp = n_det - tp
        fn = n_gt - tp
        total_tp += tp
        total_fp += fp
        total_fn += fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        all_results[stem] = {
            "gt": n_gt,
            "detections": n_det,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        }

        print(f"[{stem}]")
        print(f"  GT: {n_gt}, 检测: {n_det}")
        print(f"  TP={tp} FP={fp} FN={fn}")
        print(f"  Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}")

        # 打印匹配详情
        if tp > 0:
            print(f"  匹配详情:")
            for di in sorted(matched_det):
                dc = det_centers[di]
                sc = det_scores[di]
                # 找最近的 GT
                dists_to_gt = np.linalg.norm(gt_centers - dc, axis=1)
                gj = np.argmin(dists_to_gt)
                print(f"    det[{di}] score={sc:.3f} center=({dc[0]:.0f},{dc[1]:.0f}) "
                      f"→ GT[{gj}]({gt_centers[gj,0]:.0f},{gt_centers[gj,1]:.0f}) "
                      f"dist={dists_to_gt[gj]:.0f}px")

        if fp > 0:
            print(f"  误检:")
            for di in range(n_det):
                if di in matched_det:
                    continue
                dc = det_centers[di]
                print(f"    det[{di}] score={det_scores[di]:.3f} center=({dc[0]:.0f},{dc[1]:.0f})")

        if fn > 0:
            print(f"  漏检:")
            for gj in range(n_gt):
                if gj in matched_gt:
                    continue
                print(f"    GT[{gj}] center=({gt_centers[gj,0]:.0f},{gt_centers[gj,1]:.0f})")

        print()

    # 汇总
    total_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    total_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    total_f1 = 2 * total_precision * total_recall / (total_precision + total_recall) if (total_precision + total_recall) > 0 else 0.0

    print("=" * 50)
    print(f"汇总 (dist_thresh={DIST_THRESHOLD}px)")
    print(f"  总GT: {total_tp + total_fn}, 总检测: {total_tp + total_fp}")
    print(f"  TP={total_tp}, FP={total_fp}, FN={total_fn}")
    print(f"  Precision={total_precision:.3f} Recall={total_recall:.3f} F1={total_f1:.3f}")
    print(f"  (模块一参考: F1≈0.918)")


if __name__ == "__main__":
    main()
