#!/usr/bin/env python3
"""Diagnose assets from a trained multi-view checkpoint.

Reads ROI folders (``asset_*/``; new pipeline output or the legacy
``<scene>/module2_out/assets`` layout) and/or a pipeline records file, runs
:class:`MultiViewDiagnosisPredictor`, and writes ``predictions.json`` (+ CSV).
With ``--labels`` the paper metrics (accuracy, balanced accuracy, macro F1) are
reported as well. Legacy ``module3_train`` checkpoints are loaded transparently.

Example::

    python scripts/infer_diagnosis.py --checkpoint checkpoints/diagnosis/seed42_full.pt \\
        --assets-root out/ --output out/predictions.json --confidence-threshold 0.6
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mv_manhole.config import DiagnosisConfig  # noqa: E402
from mv_manhole.diagnosis import (  # noqa: E402
    CLASS_NAMES, MultiViewDiagnosisPredictor, classification_metrics, discover_assets, load_checkpoint,
    load_labels, load_manifest_assets, load_views)

logger = logging.getLogger("infer_diagnosis")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--assets-root", default="", help="folder with asset_*/ ROI dirs")
    ap.add_argument("--manifest", default="", help="pipeline records JSON/JSONL with asset_id + roi_paths")
    ap.add_argument("--labels", default="", help="optional ground-truth labels.json for evaluation")
    ap.add_argument("--output", default="predictions.json")
    ap.add_argument("--csv", default="", help="optional CSV with one row per asset")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dinov3-dir", default="")
    ap.add_argument("--confidence-threshold", type=float, default=0.0,
                    help="> 0: assets whose top probability is below it are labelled 'uncertain'")
    return ap.parse_args(argv)


def collect_assets(args: argparse.Namespace) -> Dict[str, List[str]]:
    """Gather ``uid -> ROI paths`` from the folder and/or manifest inputs."""
    if not (args.assets_root or args.manifest):
        raise SystemExit("Provide --assets-root and/or --manifest")
    assets: Dict[str, List[str]] = {}
    if args.assets_root:
        assets.update(discover_assets(args.assets_root))
    if args.manifest:
        assets.update(load_manifest_assets(args.manifest))
    return assets


def write_csv(path: str, results: List[dict]) -> None:
    """One row per asset: id, label, confidence, per-class probabilities."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["asset_id", "condition_id", "condition_label", "confidence", "num_views",
                         *[f"p_{n}" for n in CLASS_NAMES]])
        for r in results:
            writer.writerow([r["asset_id"], r["condition_id"], r["condition_label"], f"{r['confidence']:.4f}",
                             r["num_views"], *[f"{r['probabilities'].get(n, 0.0):.4f}" for n in CLASS_NAMES]])


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    assets = collect_assets(args)

    cfg = DiagnosisConfig(checkpoint_path=args.checkpoint, device=args.device, dinov3_dir=args.dinov3_dir,
                          confidence_threshold=args.confidence_threshold)
    model, ckpt = load_checkpoint(args.checkpoint, cfg)
    cfg = replace(model.cfg, confidence_threshold=args.confidence_threshold)
    predictor = MultiViewDiagnosisPredictor(cfg, model=model)
    logger.info("Loaded %s (backbone=%s, mode=%s, sigma_app=%s); %d assets", args.checkpoint, cfg.backbone,
                cfg.mode, cfg.use_app_consistency, len(assets))

    results: List[dict] = []
    for uid in sorted(assets):
        views = load_views(assets[uid])
        if not views:
            logger.warning("skip %s: no readable ROI images", uid)
            continue
        result = predictor.predict_rois(views)
        result["asset_id"] = uid
        results.append(result)
        logger.info("%s: %s (%.2f) views=%d", uid, result["condition_label"], result["confidence"], len(views))

    counts = Counter(r["condition_label"] for r in results)
    summary: dict = {"num_assets": len(results), "counts": dict(counts)}
    if args.labels:
        gt = load_labels(args.labels)
        scored = [r for r in results if r["asset_id"] in gt]
        if scored:
            accepted = [r for r in scored if not r.get("uncertain", False) and r["condition_id"] >= 0]
            coverage = len(accepted) / len(scored)
            if accepted:
                metrics = classification_metrics([gt[r["asset_id"]] for r in accepted],
                                                 [r["condition_id"] for r in accepted], cfg.num_classes)
            else:
                metrics = {"accuracy": 0.0, "balanced_accuracy": 0.0, "macro_f1": 0.0,
                           "per_class_f1": {}, "confusion_matrix": [], "n": 0}
            metrics.update({"total_labeled": len(scored), "accepted": len(accepted),
                            "rejected": len(scored) - len(accepted),
                            "coverage": float(coverage), "rejection_rate": float(1.0 - coverage)})
            if args.confidence_threshold > 0:
                metrics["unfiltered"] = classification_metrics(
                    [gt[r["asset_id"]] for r in scored], [r["pred_class"] for r in scored], cfg.num_classes
                )
            summary["metrics"] = metrics
            logger.info("accuracy=%.4f balanced_acc=%.4f macro_F1=%.4f (accepted=%d/%d, coverage=%.1f%%)",
                        metrics["accuracy"], metrics["balanced_accuracy"], metrics["macro_f1"],
                        len(accepted), len(scored), 100.0 * coverage)
        else:
            logger.warning("no overlap between predictions and --labels")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump({"checkpoint": args.checkpoint, "architecture": model.architecture(),
                   "summary": summary, "assets": results}, handle, indent=2, ensure_ascii=False)
    if args.csv:
        write_csv(args.csv, results)
    logger.info("summary: %s → %s", summary["counts"], args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
