"""
Count Anything 多阈值对比 — 评估不同置信度阈值下的 Precision / Recall / F1
"""

import os, sys, json, csv, time
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from count_anything.model_builder import build_count_anything_model
from sam3.model.sam3_image_processor import Sam3Processor

BASE = "/home/syb/data/syb/vscode/jinggai"
DIST_THRESH = 100

SCENES = {
    "30-5": {
        "frames": ["4x00240","4x00241","4x00242","4x00243","4x00244"],
        "gt_file": f"{BASE}/data/30-5/gt_annotations_30m.json",
    },
    "50-5": {
        "frames": ["4x00149","4x00150","4x00151","4x00152","4x00153"],
        "gt_file": f"{BASE}/data/50-5/gt_annotations_50m.json",
    },
}

THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_gt(gt_file):
    with open(gt_file) as f:
        data = json.load(f)
    result = {}
    for entry in data["frames"]:
        stem = os.path.splitext(entry["image"])[0]
        centers = [(a["cx"], a["cy"]) for a in entry["annotations"]]
        if stem not in result or len(centers) > len(result.get(stem, [])):
            result[stem] = centers
    return result


def eval_at_threshold(all_detections, gt, threshold):
    """all_detections: list of (cx, cy, score); gt: list of (cx, cy)"""
    dets = [(x,y) for x,y,s in all_detections if s >= threshold]
    det_arr = np.array(dets) if dets else np.empty((0,2))
    gt_arr = np.array(gt) if gt else np.empty((0,2))
    n_det, n_gt = len(det_arr), len(gt_arr)
    matched_gt, matched_det = set(), set()
    if n_det > 0 and n_gt > 0:
        dists = np.linalg.norm(det_arr[:, None, :] - gt_arr[None, :, :], axis=2)
        pairs = [(dists[i,j], i, j) for i in range(n_det) for j in range(n_gt)]
        for d, i, j in sorted(pairs, key=lambda x: x[0]):
            if d > DIST_THRESH: break
            if i in matched_det or j in matched_gt: continue
            matched_det.add(i); matched_gt.add(j)
    tp, fp, fn = len(matched_gt), n_det - len(matched_gt), n_gt - len(matched_gt)
    p = tp/(tp+fp) if (tp+fp)>0 else 0
    r = tp/(tp+fn) if (tp+fn)>0 else 0
    f1 = 2*p*r/(p+r) if (p+r)>0 else 0
    return tp, fp, fn, p, r, f1


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}\n")

    print("[INFO] 加载 Count Anything...")
    model = build_count_anything_model(
        device=device, eval_mode=True,
        checkpoint_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "../checkpoints/count_anything.pt"),
    )
    model.eval()
    processor = Sam3Processor(model, resolution=1008, device=device, confidence_threshold=0.0)
    print("[INFO] 加载完成\n")

    # 收集所有帧的 (score, 是否GT) 用于后续多阈值计算
    all_frame_data = {}

    for scene_name, sc in SCENES.items():
        gt_dict = load_gt(sc["gt_file"])
        for stem in sc["frames"]:
            gt = gt_dict.get(stem, [])
            img_path = os.path.join(BASE, "data", scene_name, f"{stem}.JPG")
            pil_img = Image.open(img_path).convert("RGB")
            state = processor.set_image(pil_img, state={})
            state = processor.set_text_prompt("manhole cover", state)
            boxes = state["boxes"].cpu().numpy()
            scores = state["scores"].cpu().numpy()
            centers_scores = [((b[0]+b[2])/2, (b[1]+b[3])/2, float(s)) for b, s in zip(boxes, scores)]
            all_frame_data[stem] = {"gt": gt, "dets": centers_scores}

            # 打印该帧的总检测数
            print(f"  {scene_name}/{stem}: {len(scores)} detections (全部得分>0)")

    print()

    # 多阈值评估 — 每个场景 + 总计
    print(f"{'阈值':>6} | {'场景':>6} | {'GT':>4} | {'TP':>4} {'FP':>4} {'FN':>4} | {'P':>6} {'R':>6} {'F1':>6} | {'FP减':>8}")
    print("-" * 85)

    for scene_name, sc in SCENES.items():
        gt_dict = load_gt(sc["gt_file"])
        for th in THRESHOLDS:
            total_tp = total_fp = total_fn = 0
            for stem in sc["frames"]:
                gt = gt_dict.get(stem, [])
                dets = all_frame_data[stem]["dets"]
                tp, fp, fn, _, _, _ = eval_at_threshold(dets, gt, th)
                total_tp += tp; total_fp += fp; total_fn += fn
            p = total_tp/(total_tp+total_fp) if (total_tp+total_fp)>0 else 0
            r = total_tp/(total_tp+total_fn) if (total_tp+total_fn)>0 else 0
            f1 = 2*p*r/(p+r) if (p+r)>0 else 0
            total_gt = sum(len(gt_dict.get(s,[])) for s in sc["frames"])
            # 以 th=0.0 为基准的 FP 减少比例
            fp_at_0 = None
            for prev_th in THRESHOLDS:
                if prev_th == 0.0:
                    _tp0, fp0, _fn0, _, _, _ = 0, 0, 0, 0, 0, 0
                    for stem in sc["frames"]:
                        gt = gt_dict.get(stem, [])
                        _, fp, _, _, _, _ = eval_at_threshold(all_frame_data[stem]["dets"], gt, 0.0)
                        fp0 += fp
                    fp_at_0 = fp0
                    break
            fp_reduction = (fp_at_0 - total_fp) / fp_at_0 * 100 if fp_at_0 and fp_at_0 > 0 else 0
            print(f"{th:>6.1f} | {scene_name:>6} | {total_gt:>4} | {total_tp:>4} {total_fp:>4} {total_fn:>4} | {p:>.3f} {r:>.3f} {f1:>.3f} | {fp_reduction:>7.1f}%")

    # 总计
    print("-" * 85)
    all_gt = {}
    for sn, sc in SCENES.items():
        all_gt.update(load_gt(sc["gt_file"]))
    total_gt = sum(len(v) for v in all_gt.values())
    for th in THRESHOLDS:
        total_tp = total_fp = total_fn = 0
        fp_at_0 = None
        for sn, sc in SCENES.items():
            gt_dict = load_gt(sc["gt_file"])
            for stem in sc["frames"]:
                gt = gt_dict.get(stem, [])
                dets = all_frame_data[stem]["dets"]
                tp, fp, fn, _, _, _ = eval_at_threshold(dets, gt, th)
                total_tp += tp; total_fp += fp; total_fn += fn
                if th == 0.0:
                    _, fp0, _, _, _, _ = eval_at_threshold(dets, gt, 0.0)
                    fp_at_0 = (fp_at_0 or 0) + fp0
        p = total_tp/(total_tp+total_fp) if (total_tp+total_fp)>0 else 0
        r = total_tp/(total_tp+total_fn) if (total_tp+total_fn)>0 else 0
        f1 = 2*p*r/(p+r) if (p+r)>0 else 0
        fp_reduction = (fp_at_0 - total_fp) / fp_at_0 * 100 if fp_at_0 and fp_at_0 > 0 else 0
        print(f"{th:>6.1f} | {'总计':>6} | {total_gt:>4} | {total_tp:>4} {total_fp:>4} {total_fn:>4} | {p:>.3f} {r:>.3f} {f1:>.3f} | {fp_reduction:>7.1f}%")


if __name__ == "__main__":
    main()
