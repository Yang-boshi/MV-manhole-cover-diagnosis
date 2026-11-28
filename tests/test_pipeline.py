"""Unit tests for the 4-stage streaming inspection pipeline (mv_manhole.pipeline)."""

from __future__ import annotations

import csv
import json
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List

import numpy as np
from PIL import Image

from mv_manhole.config import PipelineConfig, load_config
from run_pipeline import config_from_args
from mv_manhole.pipeline import (
    FairGPULock,
    GPUScheduler,
    PipelineComponents,
    PipelineError,
    StreamingInspectionPipeline,
    compute_windows,
)
from mv_manhole.types import (
    Detection,
    FrameDetections,
    LocalCluster,
    MergedAsset,
    ObservationRecord,
    WindowGeometry,
)


class _FakeDetector:
    """Tracks how many times each image is detected and records concurrency."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.seen_stems: List[str] = []
        self._lock = threading.Lock()

    def detect_image(self, image, frame_idx: int = 0) -> FrameDetections:
        if self.delay > 0:
            time.sleep(self.delay)
        stem = f"frame_{frame_idx:04d}"
        with self._lock:
            self.seen_stems.append(stem)
        # Emit two synthetic manhole detections per frame (one only in frames 0..3, one in frames 2..5)
        dets: List[Detection] = []
        if frame_idx <= 3:
            dets.append(Detection(cx=200.0, cy=200.0, x1=170.0, y1=170.0, x2=230.0, y2=230.0, score=0.92, n_tiles=2))
        if frame_idx >= 2:
            dets.append(Detection(cx=400.0, cy=300.0, x1=370.0, y1=270.0, x2=430.0, y2=330.0, score=0.88, n_tiles=2))
        return FrameDetections(
            frame_idx=frame_idx,
            stem=stem,
            image_path="",
            width=640,
            height=480,
            detections=dets,
        )


class _FakePi3:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.windows_run: List[int] = []

    def run_window(self, window_idx: int, frame_indices, stems, images_rgb) -> WindowGeometry:
        if self.delay > 0:
            time.sleep(self.delay)
        self.windows_run.append(window_idx)
        poses = [np.eye(4, dtype=np.float64) for _ in frame_indices]
        ptmaps = [np.ones((14, 14, 3), dtype=np.float32) for _ in frame_indices]
        return WindowGeometry(
            window_idx=window_idx,
            frame_indices=list(frame_indices),
            stems=list(stems),
            poses_c2w=poses,
            point_maps=ptmaps,
        )


class _FakeMerger:
    """Minimal incremental merger that finalizes assets once their last frame < next_window_start."""

    def __init__(self) -> None:
        self._assets: Dict[int, MergedAsset] = {}
        self._finalized: set[int] = set()

    def advance_window(self, window_idx: int, local_clusters, enu_by_cluster, next_window_start: int):
        for clu in local_clusters:
            aid = clu.local_cluster_id
            if aid not in self._assets:
                self._assets[aid] = MergedAsset(asset_id=aid)
            asset = self._assets[aid]
            asset.window_clusters.append((window_idx, clu.local_cluster_id))
            asset.observations.extend(clu.observations)
            if clu.local_cluster_id in enu_by_cluster:
                asset.enu_coords.append(enu_by_cluster[clu.local_cluster_id])

        ready: List[MergedAsset] = []
        for aid, asset in sorted(self._assets.items()):
            if aid in self._finalized or not asset.observations:
                continue
            max_f = max(o.frame_idx for o in asset.observations)
            if max_f < next_window_start:
                self._finalized.add(aid)
                ready.append(asset)
        return ready

    def flush_all(self) -> List[MergedAsset]:
        rem = []
        for aid, asset in sorted(self._assets.items()):
            if aid not in self._finalized:
                self._finalized.add(aid)
                rem.append(asset)
        return rem


def _fake_associate_window(task, geom, assoc_cfg) -> List[LocalCluster]:
    by_asset: Dict[int, List[ObservationRecord]] = {}
    for fd in task.frame_detections:
        for d in fd.detections:
            aid = 1 if d.cx < 300.0 else 2
            by_asset.setdefault(aid, []).append(
                ObservationRecord(
                    obs_id=len(by_asset.get(aid, [])),
                    frame_idx=fd.frame_idx,
                    stem=fd.stem,
                    image_path=fd.image_path,
                    u=d.cx,
                    v=d.cy,
                    bbox=d.bbox,
                    score=d.score,
                    center_weight=1.0,
                    point_world=np.array([float(aid), 0.0, 0.0], dtype=np.float64),
                )
            )
    clusters = []
    for aid, obs in sorted(by_asset.items()):
        clusters.append(
            LocalCluster(
                window_idx=task.window_idx,
                local_cluster_id=aid,
                centroid_world=np.array([float(aid), 0.0, 0.0], dtype=np.float64),
                observations=obs,
            )
        )
    return clusters


def _fake_crop_roi(img_bgr: np.ndarray, bbox, padding: int, max_side: int) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    return img_bgr[max(0, y1):max(1, y2), max(0, x1):max(1, x2)].copy()


class _FakePredictor:
    def __init__(self) -> None:
        self.calls: List[int] = []

    def predict_rois(self, roi_images: List[np.ndarray]) -> dict:
        self.calls.append(len(roi_images))
        return {
            "condition_id": 0,
            "condition_label": "intact",
            "confidence": 0.95,
            "probabilities": {"intact": 0.95, "damaged": 0.03, "displaced": 0.01, "missing": 0.01},
        }


class TestPipelineHelpers(unittest.TestCase):
    def test_compute_windows(self):
        self.assertEqual(compute_windows(6, 4, 2), [[0, 1, 2, 3], [2, 3, 4, 5]])
        with self.assertRaises(ValueError):
            compute_windows(3, 4, 2)

    def test_fair_gpu_lock_fifo_prevents_starvation(self):
        lock = FairGPULock()
        order: List[str] = []

        lock.acquire()
        t_b = threading.Thread(target=lambda: (lock.acquire(), order.append("B"), lock.release()))
        t_c = threading.Thread(target=lambda: (lock.acquire(), order.append("C"), lock.release()))
        t_b.start()
        time.sleep(0.02)
        t_c.start()
        time.sleep(0.02)
        order.append("A")
        lock.release()
        t_b.join()
        t_c.join()
        self.assertEqual(order, ["A", "B", "C"])

    def test_gpu_scheduler_multi_gpu_vs_cpu(self):
        sched = GPUScheduler(gpu_overlap=False)
        self.assertEqual(sched.normalize_device("cuda"), "cuda:0")
        self.assertEqual(sched.normalize_device("cuda:1"), "cuda:1")
        with sched.stage_context("detect", "cpu"):
            pass

    def test_default_yaml_and_cli_overrides(self):
        default_yaml = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
        cfg = load_config(default_yaml)
        self.assertEqual(cfg.window_size, 4)
        self.assertEqual(cfg.stride, 2)
        self.assertEqual(cfg.detect.tile_size, 1200)

        cli_cfg, skip_diag = config_from_args([
            "/tmp/imgs",
            "--config", str(default_yaml),
            "--detect-device", "cuda:0",
            "--pi3-device", "cuda:1",
            "--diag-device", "cpu",
            "--gpu-overlap",
            "--skip-diagnosis",
        ])
        self.assertTrue(skip_diag)
        self.assertTrue(cli_cfg.gpu_overlap)
        self.assertEqual(cli_cfg.detect.device, "cuda:0")
        self.assertEqual(cli_cfg.pi3.device, "cuda:1")
        self.assertEqual(cli_cfg.diagnosis.device, "cpu")
        self.assertEqual(cli_cfg.output_dir, "/tmp/output")


class TestStreamingPipeline(unittest.TestCase):
    def _create_dummy_sequence(self, img_dir: Path, n_frames: int = 6) -> None:
        img_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_frames):
            Image.new("RGB", (640, 480), color=(20 * i, 50, 80)).save(img_dir / f"frame_{i:04d}.jpg")

    def test_end_to_end_streaming_no_duplicate_detection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            out_dir = root / "output"
            self._create_dummy_sequence(img_dir, n_frames=6)

            cfg = PipelineConfig(
                input_dir=str(img_dir),
                output_dir=str(out_dir),
                window_size=4,
                stride=2,
                pipeline_depth=1,
                prefetch_images=True,
                save_intermediate=True,
                save_rois=True,
            )
            cfg.detect.device = "cpu"
            cfg.pi3.device = "cpu"
            cfg.diagnosis.device = "cpu"

            detector = _FakeDetector()
            pi3 = _FakePi3()
            predictor = _FakePredictor()

            comps = PipelineComponents(
                detector_factory=lambda _: detector,
                pi3_factory=lambda _: pi3,
                diagnosis_factory=lambda _: predictor,
                associate_window_fn=_fake_associate_window,
                merger_factory=lambda _: _FakeMerger(),
                crop_roi_fn=_fake_crop_roi,
                gps_loader_fn=lambda _: ({f"frame_{i:04d}": (32.0, 118.0, 50.0) for i in range(6)}, (32.0, 118.0, 0.0)),
                georef_window_fn=lambda geom, clusters, gps, ref, gcfg: {
                    c.local_cluster_id: np.array([10.0 * c.local_cluster_id, 5.0, 0.0]) for c in clusters
                },
                enu_to_gps_fn=lambda enu, ref: (ref[0] + float(enu[1]) * 1e-5, ref[1] + float(enu[0]) * 1e-5, float(enu[2])),
            )
            cfg.georef.gps_path = "dummy.txt"

            result = StreamingInspectionPipeline(cfg, components=comps).run()

            # 6 images detected ONCE each (even though 2 overlapping 4-frame windows share frames 2 & 3)
            self.assertEqual(len(detector.seen_stems), 6)
            self.assertEqual(pi3.windows_run, [0, 1])
            self.assertEqual(len(result.records), 2)
            # Asset 1 appeared in frames 0..3 -> 4 unique views; Asset 2 in frames 2..5 -> 4 unique views
            by_id = {r.asset_id: r for r in result.records}
            self.assertEqual(by_id[1].num_views, 4)
            self.assertEqual(by_id[2].num_views, 4)
            self.assertEqual(by_id[1].condition_label, "intact")
            self.assertIsNotNone(by_id[1].latitude)

            # Verify exported artifacts
            self.assertTrue((out_dir / "assets_diagnosis.jsonl").is_file())
            self.assertTrue((out_dir / "assets_diagnosis.json").is_file())
            self.assertTrue((out_dir / "assets_diagnosis.csv").is_file())
            self.assertTrue((out_dir / "assets_diagnosis.geojson").is_file())
            self.assertTrue((out_dir / "asset_manifest.json").is_file())

            with (out_dir / "assets_diagnosis.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)

            with (out_dir / "assets_diagnosis.geojson").open("r", encoding="utf-8") as f:
                gj = json.load(f)
            self.assertEqual(gj["type"], "FeatureCollection")
            self.assertEqual(len(gj["features"]), 2)
            self.assertEqual(gj["features"][0]["geometry"]["type"], "Point")

    def test_exception_in_downstream_worker_never_deadlocks_bounded_queues(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            out_dir = root / "output"
            self._create_dummy_sequence(img_dir, n_frames=8)

            cfg = PipelineConfig(
                input_dir=str(img_dir),
                output_dir=str(out_dir),
                window_size=4,
                stride=2,
                pipeline_depth=1,
                detect_queue_maxsize=1,
                pi3_queue_maxsize=1,
                diag_queue_maxsize=1,
                prefetch_images=False,
                save_intermediate=False,
                save_rois=False,
            )
            cfg.detect.device = "cpu"
            cfg.pi3.device = "cpu"
            cfg.diagnosis.device = "cpu"

            def _exploding_predictor(_cfg):
                class _Boom:
                    def predict_rois(self, rois):
                        raise RuntimeError("boom in diagnosis")
                return _Boom()

            comps = PipelineComponents(
                detector_factory=lambda _: _FakeDetector(delay=0.01),
                pi3_factory=lambda _: _FakePi3(),
                diagnosis_factory=_exploding_predictor,
                associate_window_fn=_fake_associate_window,
                merger_factory=lambda _: _FakeMerger(),
                crop_roi_fn=_fake_crop_roi,
            )

            with self.assertRaises(PipelineError) as ctx:
                StreamingInspectionPipeline(cfg, components=comps).run()
            self.assertIn("diagnosis", str(ctx.exception).lower())

    def test_cached_detections_skips_detector_invocation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            cache_dir = root / "cached_dets"
            out_dir = root / "output"
            self._create_dummy_sequence(img_dir, n_frames=4)
            cache_dir.mkdir(parents=True, exist_ok=True)
            for i in range(4):
                fd = FrameDetections(
                    frame_idx=i,
                    stem=f"frame_{i:04d}",
                    image_path=str(img_dir / f"frame_{i:04d}.jpg"),
                    width=640,
                    height=480,
                    detections=[Detection(cx=200.0, cy=200.0, x1=170.0, y1=170.0, x2=230.0, y2=230.0, score=0.9)],
                )
                with (cache_dir / f"frame_{i:04d}.json").open("w", encoding="utf-8") as f:
                    json.dump(fd.to_dict(), f)

            def _fail_if_called(_cfg):
                raise AssertionError("Detector should not be constructed when cached detections exist")

            cfg = PipelineConfig(
                input_dir=str(img_dir),
                output_dir=str(out_dir),
                cached_detections_dir=str(cache_dir),
                save_intermediate=False,
                save_rois=False,
            )
            cfg.detect.device = "cpu"
            cfg.pi3.device = "cpu"
            cfg.diagnosis.device = "cpu"

            comps = PipelineComponents(
                detector_factory=_fail_if_called,
                pi3_factory=lambda _: _FakePi3(),
                diagnosis_factory=lambda _: _FakePredictor(),
                associate_window_fn=_fake_associate_window,
                merger_factory=lambda _: _FakeMerger(),
                crop_roi_fn=_fake_crop_roi,
            )
            res = StreamingInspectionPipeline(cfg, components=comps).run()
            self.assertEqual(res.stats["frames_detected"], 0)
            self.assertEqual(res.stats["frames_cached"], 4)
            self.assertEqual(len(res.records), 1)

    def test_real_modules_integrated_with_mocked_backbones(self):
        """Exercise real CountAnythingDetector, Pi3Runner, associate_window, CrossWindowMerger, georef & Predictor."""
        import torch
        import torch.nn as nn
        from mv_manhole.detection import CountAnythingDetector
        from mv_manhole.diagnosis import MultiViewDiagnosisModel, MultiViewDiagnosisPredictor
        from mv_manhole.geometry import Pi3Runner

        class _MockProc:
            confidence_threshold = 0.0

            def set_image(self, img, state=None):
                return {}

            def set_text_prompt(self, prompt, state):
                return {"boxes": [[140, 140, 180, 180]], "scores": [0.91]}

        class _MockPi3Model:
            def __call__(self, imgs):
                # imgs shape: (1, 4, 3, H, W)
                b, n = imgs.shape[:2]
                poses = np.repeat(np.eye(4, dtype=np.float64)[None, ...], n, axis=0)
                for i in range(n):
                    poses[i, :3, 3] = np.array([float(i), 0.0, 5.0])
                pts = np.zeros((n, 28, 28, 3), dtype=np.float32)
                for i in range(n):
                    # Point map stores local coordinates so pose_c2w * pt_local == [5.0, 5.0, 0.0]
                    pts[i, :, :, 0] = 5.0 - float(i)
                    pts[i, :, :, 1] = 5.0
                    pts[i, :, :, 2] = -5.0
                return {"camera_poses": poses[None, ...], "local_points": pts[None, ...]}

        class _MockEncoder(nn.Module):
            out_dim = 768

            def __init__(self):
                super().__init__()
                self.p = nn.Linear(3, 768, bias=False)

            def forward(self, x):
                return self.p(x.mean(dim=(2, 3)))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            out_dir = root / "output"
            self._create_dummy_sequence(img_dir, n_frames=6)
            # Resize images to 320x320 so 1 tile covers each image cleanly
            for p in sorted(img_dir.glob("*.jpg")):
                Image.new("RGB", (320, 320), color=(90, 90, 90)).save(p)

            gps_file = root / "gps.txt"
            lines = ["image_name,lat,lon,abs_alt,rlt_alt\n"]
            for i in range(6):
                lines.append(f"frame_{i:04d}.jpg,32.0584,{118.7965 + i * 0.0001:.6f},75.0,50.0\n")
            gps_file.write_text("".join(lines), encoding="utf-8")

            cfg = PipelineConfig(
                input_dir=str(img_dir),
                output_dir=str(out_dir),
                window_size=4,
                stride=2,
                prefetch_images=True,
                save_intermediate=True,
                save_rois=True,
            )
            cfg.detect.device = "cpu"
            cfg.detect.tile_size = 1200
            cfg.pi3.device = "cpu"
            cfg.pi3.max_size = 28
            cfg.georef.gps_path = str(gps_file)
            cfg.diagnosis.device = "cpu"

            diag_model = MultiViewDiagnosisModel(cfg.diagnosis, pretrained=False, encoder=_MockEncoder())
            comps = PipelineComponents(
                detector_factory=lambda c: CountAnythingDetector(c.detect, processor=_MockProc()),
                pi3_factory=lambda c: Pi3Runner(c.pi3, model=_MockPi3Model()),
                diagnosis_factory=lambda c: MultiViewDiagnosisPredictor(c.diagnosis, model=diag_model),
            )
            res = StreamingInspectionPipeline(cfg, components=comps).run()
            self.assertEqual(res.stats["frames_detected"], 6)
            self.assertEqual(res.stats["windows_pi3"], 2)
            self.assertEqual(len(res.records), 1)
            self.assertEqual(res.records[0].num_views, 6)
            self.assertIsNotNone(res.records[0].latitude)
            self.assertTrue((out_dir / "assets_diagnosis.geojson").is_file())
            self.assertTrue((out_dir / "annotated_images" / "frame_0000.jpg").is_file())
            self.assertTrue((out_dir / "annotated_assets" / "asset_0000.jpg").is_file())

    def test_prefetcher_exception_propagates_root_cause(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            out_dir = root / "output"
            self._create_dummy_sequence(img_dir, n_frames=4)

            class _PrepareBoomDetector:
                def prepare_image(self, path):
                    raise OSError("corrupt jpeg header")

                def detect_image(self, inp, frame_idx=0):
                    raise AssertionError("Should not reach detect_image")

            cfg = PipelineConfig(
                input_dir=str(img_dir),
                output_dir=str(out_dir),
                prefetch_images=True,
                save_intermediate=False,
                save_rois=False,
            )
            cfg.detect.device = "cpu"
            cfg.pi3.device = "cpu"
            cfg.diagnosis.device = "cpu"

            comps = PipelineComponents(
                detector_factory=lambda _: _PrepareBoomDetector(),
                pi3_factory=lambda _: _FakePi3(),
                diagnosis_factory=lambda _: _FakePredictor(),
                associate_window_fn=_fake_associate_window,
                merger_factory=lambda _: _FakeMerger(),
                crop_roi_fn=_fake_crop_roi,
            )
            with self.assertRaises(PipelineError) as ctx:
                StreamingInspectionPipeline(cfg, components=comps).run()
            self.assertIn("corrupt jpeg header", str(ctx.exception))

    def test_no_prefetch_still_prepares_and_saves_vis(self):
        from mv_manhole.detection import CountAnythingDetector

        class _MockProc:
            confidence_threshold = 0.0

            def set_image(self, img, state=None):
                return {}

            def set_text_prompt(self, prompt, state):
                return {"boxes": [[100, 100, 140, 140]], "scores": [0.9]}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            out_dir = root / "output"
            self._create_dummy_sequence(img_dir, n_frames=4)

            cfg = PipelineConfig(
                input_dir=str(img_dir),
                output_dir=str(out_dir),
                prefetch_images=False,
                save_intermediate=True,
                save_rois=False,
            )
            cfg.detect.device = "cpu"
            cfg.detect.save_vis = True
            cfg.pi3.device = "cpu"
            cfg.diagnosis.device = "cpu"

            comps = PipelineComponents(
                detector_factory=lambda c: CountAnythingDetector(c.detect, processor=_MockProc()),
                pi3_factory=lambda _: _FakePi3(),
                diagnosis_factory=lambda _: _FakePredictor(),
                associate_window_fn=_fake_associate_window,
                merger_factory=lambda _: _FakeMerger(),
                crop_roi_fn=_fake_crop_roi,
            )
            res = StreamingInspectionPipeline(cfg, components=comps).run()
            self.assertEqual(res.stats["frames_detected"], 4)
            self.assertTrue((out_dir / "detections_vis" / "frame_0000.jpg").is_file())

    def test_low_vram_handover_never_co_loads_detect_and_pi3(self):
        events = []
        active_lock = threading.Lock()
        active_models = set()

        class _TrackedDetector:
            def __init__(self):
                with active_lock:
                    assert "pi3" not in active_models, f"Pi3 still loaded: {active_models}"
                    active_models.add("detect")
                    events.append("detect_load")

            def detect_image(self, img_path, frame_idx=0):
                return FrameDetections(
                    frame_idx=frame_idx,
                    stem=Path(img_path).stem,
                    image_path=str(img_path),
                    width=640,
                    height=480,
                    detections=[Detection(100.0, 100.0, 80.0, 80.0, 120.0, 120.0, 0.95, 2)],
                )

            def close(self):
                with active_lock:
                    active_models.discard("detect")
                    events.append("detect_close")

        class _TrackedPi3:
            def __init__(self):
                with active_lock:
                    assert "detect" not in active_models, f"Detect still loaded: {active_models}"
                    active_models.add("pi3")
                    events.append("pi3_load")

            def run_window(self, window_idx, frame_indices, stems, images_rgb):
                return WindowGeometry(
                    window_idx=window_idx,
                    frame_indices=list(frame_indices),
                    stems=list(stems),
                    poses_c2w=[np.eye(4) for _ in images_rgb],
                    point_maps=[np.zeros((14, 14, 3), dtype=np.float32) for _ in images_rgb],
                )

            def close(self):
                with active_lock:
                    active_models.discard("pi3")
                    events.append("pi3_close")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            out_dir = root / "output"
            # 10 frames, window=4, stride=2 -> 4 windows -> 2 chunks of 2 windows each
            self._create_dummy_sequence(img_dir, n_frames=10)

            cfg = PipelineConfig(
                input_dir=str(img_dir),
                output_dir=str(out_dir),
                window_size=4,
                stride=2,
                low_vram="true",
                low_vram_chunk_windows=2,
                prefetch_images=False,
                save_intermediate=False,
                save_rois=False,
            )
            cfg.detect.device = "cpu"
            cfg.pi3.device = "cpu"
            cfg.diagnosis.device = "cpu"

            comps = PipelineComponents(
                detector_factory=lambda _: _TrackedDetector(),
                pi3_factory=lambda _: _TrackedPi3(),
                diagnosis_factory=lambda _: _FakePredictor(),
                associate_window_fn=_fake_associate_window,
                merger_factory=lambda _: _FakeMerger(),
                crop_roi_fn=_fake_crop_roi,
            )
            res = StreamingInspectionPipeline(cfg, components=comps).run()
            self.assertTrue(res.stats["low_vram"])
            self.assertEqual(res.stats["frames_detected"], 10)
            self.assertEqual(res.stats["windows_pi3"], 4)
            # Must have swapped at least twice (chunk 1 + chunk 2) without ever co-loading
            self.assertGreaterEqual(events.count("detect_close"), 2)
            self.assertGreaterEqual(events.count("pi3_close"), 2)
            self.assertEqual(len(active_models), 0)


if __name__ == "__main__":
    unittest.main()
