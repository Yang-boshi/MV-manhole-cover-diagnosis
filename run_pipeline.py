#!/usr/bin/env python3
"""Unified CLI entrypoint for the 4-stage streaming UAV manhole cover inspection pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from mv_manhole.config import PipelineConfig, load_config
from mv_manhole.pipeline import PipelineComponents, StreamingInspectionPipeline


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser covering pipeline, device, and module options."""
    p = argparse.ArgumentParser(
        description="4-stage streaming UAV manhole cover inspection pipeline",
    )
    p.add_argument("input_dir", nargs="?", default="", help="Folder containing sequential UAV images")
    p.add_argument("--config", default="", help="Optional YAML config file")
    p.add_argument("--output-dir", "--output_dir", dest="output_dir", default="",
                   help="Output directory (default: <input_dir>/../output)")
    p.add_argument("--gps", default="", help="Synchronized GNSS file for georeferencing")
    p.add_argument("--ground-z-offset", "--ground_z_offset", dest="ground_z_offset",
                   type=float, default=None, help="Optional ground Z offset in ENU")

    # Windowing & threading
    p.add_argument("--window-size", "--window_size", dest="window_size", type=int, default=None)
    p.add_argument("--stride", type=int, default=None)
    p.add_argument("--pipeline-depth", "--pipeline_depth", dest="pipeline_depth", type=int, default=None)
    p.add_argument("--gpu-overlap", "--gpu_overlap", dest="gpu_overlap", action="store_true", default=None,
                   help="Allow Detect, Pi3, and Diagnosis to overlap on CUDA streams")
    p.add_argument("--low-vram", dest="low_vram", choices=["auto", "true", "false"], default="",
                   help="Offload models between Detect and Pi3 chunks ('auto' enables on <14 GiB shared GPUs)")
    p.add_argument("--low-vram-chunk-windows", type=int, default=None,
                   help="Windows per Detect/Pi3 residency chunk in low-VRAM mode (default: 4)")
    p.add_argument("--no-prefetch", dest="prefetch_images", action="store_false", default=None,
                   help="Disable background image prefetch thread")
    p.add_argument("--skip-done", "--skip_done", dest="skip_done", action="store_true", default=None,
                   help="Reuse cached per-frame detections in output_dir/detections")
    p.add_argument("--cached-detections-dir", default="", help="Directory of precomputed frame JSONs")
    p.add_argument("--no-save-intermediate", dest="save_intermediate", action="store_false", default=None)
    p.add_argument("--no-save-rois", dest="save_rois", action="store_false", default=None)
    p.add_argument("--no-save-annotated", dest="save_annotated", action="store_false", default=None,
                   help="Skip rendering final annotated images with asset ID, status, and GPS")

    # Devices
    p.add_argument("--detect-device", default="", help="Device for CountAnything (e.g. cuda:0, cpu)")
    p.add_argument("--pi3-device", default="", help="Device for Pi3X (e.g. cuda:0, cuda:1, cpu)")
    p.add_argument("--diag-device", default="", help="Device for Diagnosis (e.g. cuda:0, cuda:1, cpu)")

    # Detection
    p.add_argument("--detect-ckpt", default="", help="CountAnything checkpoint path")
    p.add_argument("--count-anything-dir", default="", help="CountAnything repository path")
    p.add_argument("--thresh", type=float, default=None, help="Final detection confidence threshold")
    p.add_argument("--no-sliding", dest="sliding", action="store_false", default=None)
    p.add_argument("--save-vis", "--save_vis", dest="save_vis", action="store_true", default=None,
                   help="Save per-frame detection visualization images")

    # Pi3
    p.add_argument("--pi3-max-size", "--pi3_max_size", dest="pi3_max_size", type=int, default=None)
    p.add_argument("--pi3-ckpt", default="", help="Pi3X checkpoint path")
    p.add_argument("--pi3-dir", default="", help="Pi3 repository path")

    # Association
    p.add_argument("--eps", type=float, default=None, help="DBSCAN eps in Pi3 world units")
    p.add_argument("--min-samples", "--min_samples", dest="min_samples", type=int, default=None)
    p.add_argument("--cross-window-px", type=float, default=None,
                   help="Shared-frame pixel matching threshold tau_p")

    # Diagnosis
    p.add_argument("--diag-ckpt", default="", help="Trained multi-view diagnosis checkpoint")
    p.add_argument("--backbone", default="", help="Diagnosis backbone name")
    p.add_argument("--dinov3-dir", default="", help="Local DINOv3 directory")
    p.add_argument("--confidence-threshold", type=float, default=None,
                   help="Confidence rejection threshold (0 disables rejection)")
    p.add_argument("--skip-diagnosis", action="store_true",
                   help="Run detect + Pi3 + association + georef without diagnosis model")

    p.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return p


def _build_overrides(ns: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}

    def _set(section: Optional[str], key: str, value: Any) -> None:
        if value is None or value == "":
            return
        if section is None:
            overrides[key] = value
        else:
            overrides.setdefault(section, {})[key] = value

    _set(None, "input_dir", ns.input_dir)
    _set(None, "output_dir", ns.output_dir)
    _set(None, "window_size", ns.window_size)
    _set(None, "stride", ns.stride)
    _set(None, "pipeline_depth", ns.pipeline_depth)
    _set(None, "gpu_overlap", ns.gpu_overlap)
    _set(None, "low_vram", ns.low_vram)
    _set(None, "low_vram_chunk_windows", ns.low_vram_chunk_windows)
    _set(None, "prefetch_images", ns.prefetch_images)
    _set(None, "skip_done", ns.skip_done)
    _set(None, "cached_detections_dir", ns.cached_detections_dir)
    _set(None, "save_intermediate", ns.save_intermediate)
    _set(None, "save_rois", ns.save_rois)
    _set(None, "save_annotated", ns.save_annotated)

    _set("detect", "device", ns.detect_device)
    _set("detect", "ckpt_path", ns.detect_ckpt)
    _set("detect", "count_anything_dir", ns.count_anything_dir)
    _set("detect", "final_thresh", ns.thresh)
    _set("detect", "sliding", ns.sliding)
    _set("detect", "save_vis", ns.save_vis)

    _set("pi3", "device", ns.pi3_device)
    _set("pi3", "max_size", ns.pi3_max_size)
    _set("pi3", "ckpt_path", ns.pi3_ckpt)
    _set("pi3", "pi3_dir", ns.pi3_dir)

    _set("assoc", "eps", ns.eps)
    _set("assoc", "min_samples", ns.min_samples)
    _set("assoc", "cross_window_px_thresh", ns.cross_window_px)

    _set("georef", "gps_path", ns.gps)
    _set("georef", "ground_z_offset", ns.ground_z_offset)

    _set("diagnosis", "device", ns.diag_device)
    _set("diagnosis", "checkpoint_path", ns.diag_ckpt)
    _set("diagnosis", "backbone", ns.backbone)
    _set("diagnosis", "dinov3_dir", ns.dinov3_dir)
    _set("diagnosis", "confidence_threshold", ns.confidence_threshold)

    return overrides


def config_from_args(args: Optional[Sequence[str]] = None) -> tuple[PipelineConfig, bool]:
    """Parse CLI arguments and merge them on top of YAML config."""
    parser = build_parser()
    ns = parser.parse_args(args)
    yaml_path = ns.config if ns.config else None
    cfg = load_config(yaml_path=yaml_path, overrides=_build_overrides(ns))

    if not cfg.input_dir:
        parser.error("input_dir must be provided via positional arg or YAML config")

    if not cfg.output_dir:
        cfg.output_dir = str(Path(cfg.input_dir).resolve().parent / "output")

    return cfg, bool(ns.skip_diagnosis)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint."""
    cfg, skip_diagnosis = config_from_args(argv)
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    verbose = "--verbose" in raw_args
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(threadName)s %(name)s: %(message)s",
    )

    pipeline = StreamingInspectionPipeline(
        cfg=cfg,
        components=PipelineComponents(skip_diagnosis=skip_diagnosis),
    )
    result = pipeline.run()
    print(
        f"[DONE] Processed {result.stats.get('num_images', 0)} images, "
        f"{result.stats.get('num_windows', 0)} windows, "
        f"{len(result.records)} assets in {result.stats.get('total_seconds', 0.0):.2f}s "
        f"-> {result.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
