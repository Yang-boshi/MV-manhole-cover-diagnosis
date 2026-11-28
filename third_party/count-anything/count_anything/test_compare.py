"""
Count Anything vs Module 1 (Grounding DINO + SAM) — 全面定量对比
对所有 30-5 (5帧) 和 50-5 (5帧) 进行检测评估
"""

import os, sys, json, csv, time
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from count_anything.model_builder import build_count_anything_model
from sam3.model.sam3_image_processor import Sam3Processor

BASE = "/home/syb/data/syb/vscode/jinggai"
DETECT_CONF = 0.3
DIST_THRESH = 100  # 质心匹配阈值（像素）

SCENES = {
    "30-5": {
        "frames": ["4x00240", "4x00241", "4x00242", "4x00243", "4x00244"],
        "gt_file": f"{BASE}/data/30-5/gt_annotations_30m.json",
        "m1_centroids_dir": f"{BASE}/scripts/output/30-5",
    },
    "50-5": {
        "frames": ["4x00149", "4x00150", "4x00151", "4x00152", "4x00153"],
        "gt_file": f"{BASE}/data/50-5/gt_annotations_50m.json",
        "m1_centroids_dir": f"{BASE}/scripts/output/50-5",
    },
}


def load_gt(gt_file):
    """返回 dict: stem -> list of (cx, cy)"""
    with open(gt_file) as f:
        data = json.load(f)
    result = {}
    for entry in data["frames"]:
        stem = os.path.splitext(entry["image"])[0]
        centers = [(a["cx"], a["cy"]) for a in entry["annotations"]]
        if stem not in result or len(centers) > len(result.get(stem, [])):
            result[stem] = centers  # 取有标注的 entry
    return result


def load_m1_centroids(scene_cfg):
    """返回 dict: stem -> list of (cx, cy)"""
    result = {}
    for stem in scene_cfg["frames"]:
        csv_path = os.path.join(scene_cfg["m1_centroids_dir"], stem, "centroids.csv")
        centers = []
        if os.path.exists(csv_path):
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    centers.append((float(row["cx"]), float(row["cy"])))
        result[stem] = centers
    return result


def eval_method(detections, gt):
    """detections & gt: list of (cx, cy); 返回 (tp, fp, fn)"""
    det_arr = np.array(detections)
    gt_arr = np.array(gt)
    n_det, n_gt = len(det_arr), len(gt_arr)
    matched_gt, matched_det = set(), set()
    if n_det > 0 and n_gt > 0:
        dists = np.linalg.norm(det_arr[:, None, :] - gt_arr[None, :, :], axis=2)
        pairs = [(dists[i, j], i, j) for i in range(n_det) for j in range(n_gt)]
        for d, i, j in sorted(pairs, key=lambda x: x[0]):
            if d > DIST_THRESH:
                break
            if i in matched_det or j in matched_gt:
                continue
            matched_det.add(i)
            matched_gt.add(j)
    return len(matched_gt), n_det - len(matched_gt), n_gt - len(matched_gt)


def print_table(rows, headers):
    col_widths = [max(len(str(r[i])) for r in rows + [headers]) for i in range(len(headers))]
    fmt = "  ".join(f"{{:{w}}}" for w in col_widths)
    sep = "  ".join("-" * w for w in col_widths)
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(*r))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}\n")

    # 加载 Count Anything 模型
    print("[INFO] 加载 Count Anything...")
    model = build_count_anything_model(
        device=device, eval_mode=True,
        checkpoint_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "../checkpoints/count_anything.pt"),
    )
    model.eval()
    processor = Sam3Processor(model, resolution=1008, device=device,
                              confidence_threshold=DETECT_CONF)
    print("[INFO] 加载完成\n")

    all_rows = []
    scene_totals = {}  # scene -> {ca: {tp,fp,fn}, m1: {tp,fp,fn}}

    for scene_name, sc in SCENES.items():
        gt_dict = load_gt(sc["gt_file"])
        m1_dict = load_m1_centroids(sc)

        ca_tot = {"tp": 0, "fp": 0, "fn": 0}
        m1_tot = {"tp": 0, "fp": 0, "fn": 0}
        scene_n_gt = 0

        for stem in sc["frames"]:
            gt = gt_dict.get(stem, [])
            gt_n = len(gt)
            scene_n_gt += gt_n

            # Count Anything
            img_path = os.path.join(BASE, "data", scene_name, f"{stem}.JPG")
            if os.path.exists(img_path):
                pil_img = Image.open(img_path).convert("RGB")
                t0 = time.time()
                state = processor.set_image(pil_img, state={})
                state = processor.set_text_prompt("manhole cover", state)
                boxes = state["boxes"].cpu().numpy()
                scores = state["scores"].cpu().numpy()
                ca_centers = [((b[0]+b[2])/2, (b[1]+b[3])/2) for b in boxes]
                ca_elapsed = time.time() - t0
            else:
                ca_centers = []
                ca_elapsed = 0

            ca_tp, ca_fp, ca_fn = eval_method(ca_centers, gt)
            ca_tot["tp"] += ca_tp
            ca_tot["fp"] += ca_fp
            ca_tot["fn"] += ca_fn

            # Module 1
            m1_centers = m1_dict.get(stem, [])
            m1_tp, m1_fp, m1_fn = eval_method(m1_centers, gt)
            m1_tot["tp"] += m1_tp
            m1_tot["fp"] += m1_fp
            m1_tot["fn"] += m1_fn

            def f1(t, f, n):
                p = t / (t + f) if (t + f) > 0 else 0
                r = t / (t + n) if (t + n) > 0 else 0
                return 2*p*r/(p+r) if (p+r) > 0 else 0, p, r

            ca_f1, ca_p, ca_r = f1(ca_tp, ca_fp, ca_fn)
            m1_f1, m1_p, m1_r = f1(m1_tp, m1_fp, m1_fn)

            all_rows.append([
                f"{scene_name}/{stem}", gt_n,
                f"{m1_tp}+{m1_fp}", f"{m1_p:.3f}", f"{m1_r:.3f}", f"{m1_f1:.3f}",
                f"{ca_tp}+{ca_fp}", f"{ca_p:.3f}", f"{ca_r:.3f}", f"{ca_f1:.3f}",
            ])

        scene_totals[scene_name] = {"ca": ca_tot, "m1": m1_tot}

        # 场景汇总行（累计）
        def scene_summary(tot, n_gt):
            p = tot["tp"] / (tot["tp"] + tot["fp"]) if (tot["tp"] + tot["fp"]) > 0 else 0
            r = tot["tp"] / (tot["tp"] + tot["fn"]) if (tot["tp"] + tot["fn"]) > 0 else 0
            f = 2*p*r/(p+r) if (p+r) > 0 else 0
            return f"{tot['tp']}+{tot['fp']}", f"{p:.3f}", f"{r:.3f}", f"{f:.3f}"

        m1_s = scene_summary(m1_tot, scene_n_gt)
        ca_s = scene_summary(ca_tot, scene_n_gt)
        all_rows.append([
            f"{scene_name} 合计", scene_n_gt,
            *m1_s, *ca_s,
        ])

    # 全部合计
    grand = {"ca": {"tp": 0, "fp": 0, "fn": 0}, "m1": {"tp": 0, "fp": 0, "fn": 0}}
    grand_n_gt = 0
    for sn in SCENES:
        for k in grand:
            for m in grand[k]:
                grand[k][m] += scene_totals[sn][k][m]
        grand_n_gt += sum(len(load_gt(SCENES[sn]["gt_file"]).get(s, [])) for s in SCENES[sn]["frames"])

    def grand_summary(k):
        t = grand[k]["tp"]; f = grand[k]["fp"]; n = grand[k]["fn"]
        p = t/(t+f) if (t+f)>0 else 0
        r = t/(t+n) if (t+n)>0 else 0
        f1 = 2*p*r/(p+r) if (p+r)>0 else 0
        return f"{t}+{f}", f"{p:.3f}", f"{r:.3f}", f"{f1:.3f}"

    all_rows.append([
        "总计", grand_n_gt,
        *grand_summary("m1"), *grand_summary("ca"),
    ])

    headers = ["图像", "GT", "M1 TP+FP", "M1 P", "M1 R", "M1 F1",
               "CA TP+FP", "CA P", "CA R", "CA F1"]
    print_table(all_rows, headers)


if __name__ == "__main__":
    main()
