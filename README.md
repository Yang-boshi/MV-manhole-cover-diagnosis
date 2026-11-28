# MV-Manhole: Asset-Level Multi-View UAV Manhole Cover Inspection

A modular, streaming 4-stage pipeline for **asset-level multi-view manhole cover inspection and GNSS-assisted georeferencing** from sequential UAV imagery.

## Architecture

```
UAV Image Sequence (I_0, I_1, ...)
   │
   ▼  [Thread 1 + CPU Prefetcher]  (each unique image detected ONCE)
Candidate Extraction (mv_manhole/detection.py)
   │  CountAnything (SAM3) + 1200px / 0.4-overlap sliding window
   │  Cross-tile consistency filter (n_j >= 2 OR max_score >= 0.8, no border bypass)
   │  Assembles 4-frame windows [2m, 2m+1, 2m+2, 2m+3] & evicts stale frames
   ▼
Feed-Forward Visual Geometry (mv_manhole/geometry.py)  [Thread 2]
   │  Pi3X resident inference -> camera-to-world poses + local 3D point maps
   ▼
Association, Georeferencing & Merging (mv_manhole/association.py, georef.py, geo_utils.py)  [Thread 3, CPU]
   │  Point-map projection + 3D DBSCAN (eps=0.04, min_samples=2, >=2 distinct frames)
   │  Per-window Umeyama Sim(3) GNSS anchoring -> ENU
   │  Incremental Union-Find cross-window identity propagation (tau_p <= 10 px, 1-to-1)
   │  Observation de-duplication + ROI cropping as assets pass window horizon
   ▼
Multi-View Condition Diagnosis (mv_manhole/diagnosis.py)  [Thread 4]
   │  Frozen encoder (DINOv3 / ResNet50 / EfficientNet-B0 / Swin-T / ConvNeXt-T / ViT-B/16)
   │  Linear+ReLU adapter (256-d) + Attention MIL + Population Std (unbiased=False)
   │  512 -> 128 -> 4 classifier (intact, damaged, displaced, missing) + optional rejection
   ▼
Streaming Outputs: assets_diagnosis.jsonl, assets_diagnosis.json, assets_diagnosis.csv, assets_diagnosis.geojson
```

## Streaming & GPU Scheduling Highlights

- **Zero duplicate detection**: Each UAV frame is detected once (not twice across overlapping windows).
- **No batch-level stalls**: As soon as frames `[2m, 2m+1, 2m+2, 2m+3]` finish detection, the 4-frame window is dispatched immediately to Pi3X.
- **Fair single-GPU scheduling & multi-GPU overlap**:
  - Single GPU (`--detect-device cuda --pi3-device cuda --diag-device cuda`): `FairGPULock` serializes CUDA inference per frame/window in strict FIFO order so detection never starves Pi3 or diagnosis.
  - Concurrent CUDA streams (`--gpu-overlap`): Allows stages to overlap on separate CUDA streams when VRAM allows.
  - Multi-GPU: Assign distinct devices (e.g., `--detect-device cuda:0 --pi3-device cuda:1 --diag-device cuda:1`) so stages run concurrently without locking each other.
- **Deadlock-free bounded queues**: All bounded queues poll `error_event` on put/get and drain safely on failure.

## Installation

```bash
conda create -n mv-manhole python=3.10 -y
conda activate mv-manhole
pip install -r requirements.txt
pip install -e .
```

All bundled third-party modules and pretrained weights live inside the repository:
- `third_party/count-anything/` & `weights/count_anything/count_anything.pt` (Count Anything / SAM3)
- `third_party/Pi3/` & `weights/pi3/model.safetensors` (Pi3X)
- `weights/dinov3_vitb16/` (local DINOv3 ViT-B/16 weights)
- `weights/diagnosis/dinov3_best_model.pt` (trained multi-view condition classifier)

You can still override any of them via CLI flags, `configs/default.yaml`, or `COUNT_ANYTHING_DIR` / `COUNT_ANYTHING_CKPT` / `PI3_DIR` / `PI3_CKPT` / `DINOV3_DIR`.

## Quick Start

### End-to-End Streaming Pipeline

```bash
python run_pipeline.py /path/to/uav_images \
  --config configs/default.yaml \
  --gps /path/to/gps_float.txt \
  --output-dir /path/to/output \
  --confidence-threshold 0.6
```

Key options:
- `--low-vram {auto,true,false}` / `--low-vram-chunk-windows N`: Automatically enabled on `< 14 GiB` shared GPUs (e.g., 8 GB RTX 4060) to swap Detect/Pi3 GPU residency cleanly between chunks and run diagnosis on CPU.
- `--detect-device`, `--pi3-device`, `--diag-device`: Assign CPU or specific CUDA devices per stage.
- `--gpu-overlap`: Enable concurrent CUDA-stream execution across GPU stages.
- `--cached-detections-dir` or `--skip-done`: Reuse per-frame detection JSONs without re-running CountAnything.
- `--confidence-threshold 0.6`: Reject low-confidence assets as `"uncertain"`.
- `--skip-diagnosis`: Run detection, Pi3 geometry, association, and georeferencing without a diagnosis checkpoint.
- `--no-save-annotated`: Skip rendering annotated full frames (`annotated_images/`) and per-asset ROI sheets (`annotated_assets/`).

### Training & Standalone Diagnosis

```bash
# Interactive asset labeling
python scripts/label_assets.py --assets-root /path/to/output --labels labels.json

# Multi-view condition classifier training (5-fold CV, oversampling, ablation flags)
python scripts/train_diagnosis.py --assets-root /path/to/output --labels labels.json --backbone dinov3 --kfold 5 --oversample

# Standalone diagnosis inference on asset manifest or directory
python scripts/infer_diagnosis.py --checkpoint best_model.pt --manifest /path/to/output/asset_manifest.json
```

## Outputs

Under `--output-dir`:
- `assets_diagnosis.jsonl`: Incremental per-asset records flushed as each asset completes.
- `assets_diagnosis.json`: Final consolidated list of `AssetDiagnosisRecord` entries.
- `assets_diagnosis.csv`: Flat tabular summary for GIS/spreadsheet tools.
- `assets_diagnosis.geojson`: WGS84 `FeatureCollection` of georeferenced manhole cover assets.
- `asset_manifest.json`: Index of de-duplicated per-asset ROI crops for standalone training/inference.
- `assets/asset_XXXX/*.jpg`: De-duplicated ROI crops per physical asset.
- `annotated_images/<frame>.jpg`: Full UAV frames with per-asset color-coded boxes, asset ID, condition status, and geographic coordinates.
- `annotated_assets/asset_XXXX.jpg`: Multi-view ROI contact sheets per physical asset.
- `assets_observations.json`: Saved per-asset bounding boxes for offline re-rendering via `python -m mv_manhole.visualize --output-dir <output_dir>`.

## Testing

```bash
conda run -n jing-gai python -m unittest discover -s tests -v
```
