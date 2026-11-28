"""4-stage streaming producer-consumer pipeline for UAV manhole cover inspection.

Stages:
    Thread 1 (FrameDetectWorker + optional ImagePrefetcher):
        Detects each unique UAV frame exactly once in sequence order and
        assembles 4-frame sliding windows as soon as their frames complete.
    Thread 2 (Pi3Worker):
        Runs Pi3X once per 4-frame window as soon as the window is ready.
    Thread 3 (AssocGeorefMergeWorker, pure CPU):
        Runs within-window 3D DBSCAN, per-window Sim(3) GNSS anchoring, and
        incremental cross-window Union-Find merging. As soon as an asset's
        observations fall behind the active window horizon, crops de-duplicated
        ROIs and emits the finalized MergedAsset.
    Thread 4 (DiagnosisWorker):
        Runs multi-view condition diagnosis on each finalized asset as it
        arrives, streaming incremental JSONL and writing final JSON/CSV/GeoJSON.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import csv
import json
import logging
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from mv_manhole.config import PipelineConfig
from mv_manhole.types import (
    CONDITION_LABELS,
    AssetDiagnosisRecord,
    FrameDetections,
    LocalCluster,
    MergedAsset,
    ObservationRecord,
    WindowGeometry,
)

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_CANCELLED = object()
_GPU_YIELD = object()


class _GpuHandover:
    """Coordinates exclusive GPU residency between Detect and Pi3 in low-VRAM mode."""

    def __init__(self, enabled: bool, error_event: threading.Event) -> None:
        self.enabled = enabled
        self.error_event = error_event
        self._cond = threading.Condition()
        self._owner = "detect"

    def wait_turn(self, role: str) -> bool:
        if not self.enabled:
            return not self.error_event.is_set()
        with self._cond:
            while self._owner != role and not self.error_event.is_set():
                self._cond.wait(timeout=0.05)
            return not self.error_event.is_set()

    def handoff(self, next_owner: str) -> None:
        if not self.enabled:
            return
        with self._cond:
            self._owner = next_owner
            self._cond.notify_all()

    def wake_all(self) -> None:
        with self._cond:
            self._cond.notify_all()


class PipelineError(RuntimeError):
    """Raised when one or more streaming pipeline workers fail."""

    def __init__(self, message: str, worker_errors: Optional[List[Tuple[str, BaseException]]] = None):
        super().__init__(message)
        self.worker_errors = worker_errors or []


@dataclass
class WindowTask:
    """Payload passed from Stage 1 (Detect) to Stage 2 (Pi3)."""

    window_idx: int
    frame_indices: List[int]
    frame_detections: List[FrameDetections]


@dataclass
class Pi3WindowResult:
    """Payload passed from Stage 2 (Pi3) to Stage 3 (Association + Georef)."""

    window_task: WindowTask
    geometry: WindowGeometry


@dataclass
class FinalizedAssetTask:
    """Payload passed from Stage 3 (Association/Merge) to Stage 4 (Diagnosis)."""

    asset: MergedAsset
    roi_images: List[np.ndarray]
    roi_paths: List[str]


@dataclass
class PipelineResult:
    """Structured summary returned by StreamingInspectionPipeline.run()."""

    records: List[AssetDiagnosisRecord] = field(default_factory=list)
    assets: List[MergedAsset] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    output_dir: str = ""


@dataclass
class PipelineComponents:
    """Optional dependency-injection hooks for testing or custom backends."""

    detector_factory: Optional[Callable[[PipelineConfig], Any]] = None
    pi3_factory: Optional[Callable[[PipelineConfig], Any]] = None
    diagnosis_factory: Optional[Callable[[PipelineConfig], Any]] = None
    associate_window_fn: Optional[Callable[[WindowTask, WindowGeometry, Any], List[LocalCluster]]] = None
    merger_factory: Optional[Callable[[PipelineConfig], Any]] = None
    gps_loader_fn: Optional[Callable[[str], Any]] = None
    georef_window_fn: Optional[Callable[..., Dict[int, np.ndarray]]] = None
    enu_to_gps_fn: Optional[Callable[[np.ndarray, Tuple[float, float, float]], Tuple[float, float, float]]] = None
    crop_roi_fn: Optional[Callable[[np.ndarray, Tuple[float, float, float, float], int, int], Optional[np.ndarray]]] = None
    skip_diagnosis: bool = False


class FairGPULock:
    """FIFO-fair mutex preventing GPU starvation between detection and downstream stages."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._locked = False
        self._waiters: collections.deque[int] = collections.deque()
        self._next_token = 0

    def acquire(self) -> None:
        with self._cond:
            if not self._locked and not self._waiters:
                self._locked = True
                return
            token = self._next_token
            self._next_token += 1
            self._waiters.append(token)
            while self._locked or self._waiters[0] != token:
                self._cond.wait()
            self._waiters.popleft()
            self._locked = True

    def release(self) -> None:
        with self._cond:
            self._locked = False
            self._cond.notify_all()

    @contextlib.contextmanager
    def context(self):
        self.acquire()
        try:
            yield
        finally:
            self.release()


class GPUScheduler:
    """Coordinates GPU access across stages with optional overlap and multi-GPU isolation."""

    def __init__(self, gpu_overlap: bool = False) -> None:
        self.gpu_overlap = gpu_overlap
        self._locks: Dict[str, FairGPULock] = {}
        self._guard = threading.Lock()
        self._streams: Dict[Tuple[str, str], Any] = {}

    @staticmethod
    def normalize_device(device: str) -> str:
        dev = (device or "cpu").strip().lower()
        if dev == "cuda":
            return "cuda:0"
        return dev

    def _get_lock(self, norm_device: str) -> FairGPULock:
        with self._guard:
            if norm_device not in self._locks:
                self._locks[norm_device] = FairGPULock()
            return self._locks[norm_device]

    def _get_stream(self, stage: str, norm_device: str) -> Any:
        if not norm_device.startswith("cuda"):
            return None
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            key = (stage, norm_device)
            with self._guard:
                if key not in self._streams:
                    self._streams[key] = torch.cuda.Stream(device=norm_device)
                return self._streams[key]
        except Exception:
            return None

    @contextlib.contextmanager
    def stage_context(self, stage: str, device: str):
        norm_dev = self.normalize_device(device)
        if not norm_dev.startswith("cuda"):
            yield
            return

        if self.gpu_overlap:
            stream = self._get_stream(stage, norm_dev)
            if stream is not None:
                import torch

                with torch.cuda.stream(stream):
                    yield
                stream.synchronize()
            else:
                yield
            return

        lock = self._get_lock(norm_dev)
        with lock.context():
            yield


def list_images(input_dir: str | Path) -> List[Path]:
    """List sorted image paths inside input_dir."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Input image directory does not exist: {root}")
    files = [
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    files.sort(key=lambda p: p.name)
    return files


def compute_windows(
    num_frames: int,
    window_size: int = 4,
    stride: int = 2,
) -> List[List[int]]:
    """Compute sliding-window frame index lists [2m, 2m+1, 2m+2, 2m+3]."""
    if window_size <= 0 or stride <= 0:
        raise ValueError(f"window_size and stride must be positive, got {window_size}, {stride}")
    if num_frames < window_size:
        raise ValueError(f"Need at least {window_size} images, found {num_frames}")
    starts = list(range(0, num_frames - window_size + 1, stride))
    return [list(range(s, s + window_size)) for s in starts]


def _put_with_cancel(
    q: queue.Queue,
    item: Any,
    error_event: threading.Event,
    timeout: float = 0.05,
) -> bool:
    while not error_event.is_set():
        try:
            q.put(item, timeout=timeout)
            return True
        except queue.Full:
            continue
    return False


def _get_with_cancel(
    q: queue.Queue,
    error_event: threading.Event,
    timeout: float = 0.05,
) -> Tuple[bool, Any]:
    while not error_event.is_set():
        try:
            return True, q.get(timeout=timeout)
        except queue.Empty:
            continue
    return False, _CANCELLED


def _send_sentinel(q: queue.Queue, error_event: threading.Event) -> None:
    """Best-effort sentinel delivery that never deadlocks a bounded queue."""
    while True:
        try:
            q.put(None, timeout=0.05)
            return
        except queue.Full:
            if error_event.is_set():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            else:
                continue


class _BoundedImageCache:
    """Small LRU cache of BGR images to avoid repeated 6144x4096 JPEG decodes."""

    def __init__(self, maxsize: int = 8) -> None:
        self.maxsize = max(1, maxsize)
        self._cache: "collections.OrderedDict[str, np.ndarray]" = collections.OrderedDict()

    def get(self, image_path: str) -> np.ndarray:
        if image_path in self._cache:
            self._cache.move_to_end(image_path)
            return self._cache[image_path]
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot read image for ROI cropping: {image_path}")
        self._cache[image_path] = img
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return img


class _ImagePrefetcher(threading.Thread):
    """Background disk reader (and optional CPU tiler) feeding FrameDetectWorker."""

    def __init__(
        self,
        indexed_paths: Sequence[Tuple[int, Path]],
        out_q: queue.Queue,
        error_event: threading.Event,
        errors: List[Tuple[str, BaseException]],
        errors_lock: threading.Lock,
        prepare_fn: Optional[Callable[[str], Any]] = None,
    ) -> None:
        super().__init__(name="image-prefetch", daemon=True)
        self.indexed_paths = indexed_paths
        self.out_q = out_q
        self.error_event = error_event
        self.errors = errors
        self.errors_lock = errors_lock
        self.prepare_fn = prepare_fn

    def run(self) -> None:
        try:
            for frame_idx, img_path in self.indexed_paths:
                if self.error_event.is_set():
                    break
                if self.prepare_fn is not None:
                    prepared = self.prepare_fn(str(img_path))
                else:
                    with Image.open(img_path) as im:
                        prepared = im.convert("RGB")
                if not _put_with_cancel(
                    self.out_q, (frame_idx, img_path, prepared), self.error_event
                ):
                    break
        except BaseException as exc:
            logger.exception("Image prefetcher failed: %s", exc)
            with self.errors_lock:
                self.errors.append((self.name, exc))
            self.error_event.set()
        finally:
            _send_sentinel(self.out_q, self.error_event)


class FrameDetectWorker(threading.Thread):
    """Stage 1: Detect each unique frame once and stream complete windows to Stage 2."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        windows: Sequence[List[int]],
        out_q: queue.Queue,
        cfg: PipelineConfig,
        scheduler: GPUScheduler,
        error_event: threading.Event,
        errors: List[Tuple[str, BaseException]],
        errors_lock: threading.Lock,
        components: PipelineComponents,
        stats: Dict[str, Any],
        handover: Optional[_GpuHandover] = None,
    ) -> None:
        super().__init__(name="detect-worker", daemon=True)
        self.image_paths = list(image_paths)
        self.windows = [list(w) for w in windows]
        self.out_q = out_q
        self.cfg = cfg
        self.scheduler = scheduler
        self.error_event = error_event
        self.errors = errors
        self.errors_lock = errors_lock
        self.components = components
        self.stats = stats
        self.handover = handover

    def _build_detector(self) -> Any:
        if self.components.detector_factory is not None:
            return self.components.detector_factory(self.cfg)
        from mv_manhole.detection import CountAnythingDetector

        return CountAnythingDetector(self.cfg.detect)

    def _try_load_cached(self, frame_idx: int, img_path: Path) -> Optional[FrameDetections]:
        stem = img_path.stem
        candidates: List[Path] = []
        if self.cfg.cached_detections_dir:
            base = Path(self.cfg.cached_detections_dir)
            candidates.extend([
                base / f"{stem}.json",
                base / stem / "detections.json",
            ])
        if self.cfg.skip_done and self.cfg.output_dir:
            out_base = Path(self.cfg.output_dir) / "detections"
            candidates.append(out_base / f"{stem}.json")

        for path in candidates:
            if path.is_file():
                with path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                det = FrameDetections.from_dict(data)
                det.frame_idx = frame_idx
                det.image_path = str(img_path)
                return det
        return None

    def _save_frame_detections(self, frame_det: FrameDetections) -> None:
        if not self.cfg.output_dir:
            return
        out_root = Path(self.cfg.output_dir)
        if self.cfg.save_intermediate:
            det_dir = out_root / "detections"
            det_dir.mkdir(parents=True, exist_ok=True)
            out_path = det_dir / f"{frame_det.stem}.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(frame_det.to_dict(), f, indent=2)

        if self.cfg.detect.save_vis and frame_det.image_path:
            vis_dir = out_root / "detections_vis"
            vis_dir.mkdir(parents=True, exist_ok=True)
            img = cv2.imread(frame_det.image_path, cv2.IMREAD_COLOR)
            if img is not None:
                for det in frame_det.detections:
                    pt1 = (int(round(det.x1)), int(round(det.y1)))
                    pt2 = (int(round(det.x2)), int(round(det.y2)))
                    cv2.rectangle(img, pt1, pt2, (0, 255, 0), 2)
                    cv2.putText(
                        img,
                        f"{det.score:.2f} (n={det.n_tiles})",
                        (pt1[0], max(12, pt1[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.imwrite(str(vis_dir / f"{frame_det.stem}.jpg"), img)

    def _iter_inputs(self) -> Iterable[Tuple[int, Path, Optional[FrameDetections], Optional[Any]]]:
        max_frame_idx = max(idx for w in self.windows for idx in w)
        needed = [(i, self.image_paths[i]) for i in range(max_frame_idx + 1)]

        to_prefetch: List[Tuple[int, Path]] = []
        cached_map: Dict[int, Optional[FrameDetections]] = {}
        for frame_idx, img_path in needed:
            cached = self._try_load_cached(frame_idx, img_path)
            cached_map[frame_idx] = cached
            if cached is None:
                to_prefetch.append((frame_idx, img_path))

        if to_prefetch and self._detector is None:
            with self.scheduler.stage_context("detect", self.cfg.detect.device):
                self._detector = self._build_detector()

        if not self.cfg.prefetch_images or not to_prefetch:
            for frame_idx, img_path in needed:
                yield frame_idx, img_path, cached_map[frame_idx], None
            return

        prepare_fn = getattr(self._detector, "prepare_image", None)
        prefetch_q: queue.Queue = queue.Queue(maxsize=2)
        prefetcher = _ImagePrefetcher(
            to_prefetch,
            prefetch_q,
            self.error_event,
            self.errors,
            self.errors_lock,
            prepare_fn=prepare_fn,
        )
        prefetcher.start()
        try:
            for frame_idx, img_path in needed:
                if self.error_event.is_set():
                    break
                cached = cached_map[frame_idx]
                if cached is not None:
                    yield frame_idx, img_path, cached, None
                    continue
                ok, item = _get_with_cancel(prefetch_q, self.error_event)
                if not ok or item is None:
                    break
                pf_idx, pf_path, prepared = item
                yield pf_idx, pf_path, None, prepared
        finally:
            prefetcher.join(timeout=2.0)

    def _unload_detector(self) -> None:
        if self._detector is not None and hasattr(self._detector, "close"):
            try:
                self._detector.close()
            except Exception:
                pass
        self._detector = None

    def run(self) -> None:
        t_start = time.perf_counter()
        self._detector = None
        frame_cache: Dict[int, FrameDetections] = {}
        next_win_pos = 0
        detected_count = 0
        cached_count = 0
        windows_in_chunk = 0
        chunk_limit = max(1, int(getattr(self.cfg, "low_vram_chunk_windows", 4)))

        try:
            for frame_idx, img_path, cached_det, prepared in self._iter_inputs():
                if self.error_event.is_set():
                    break

                if cached_det is not None:
                    frame_det = cached_det
                    cached_count += 1
                else:
                    if self.handover is not None and not self.handover.wait_turn("detect"):
                        break
                    if self._detector is None:
                        with self.scheduler.stage_context("detect", self.cfg.detect.device):
                            self._detector = self._build_detector()
                    if prepared is not None:
                        inp: Any = prepared
                    elif hasattr(self._detector, "prepare_image"):
                        # Run CPU decode & sliding-window tiling outside the GPU lock.
                        inp = self._detector.prepare_image(str(img_path))
                    else:
                        inp = str(img_path)
                    with self.scheduler.stage_context("detect", self.cfg.detect.device):
                        frame_det = self._call_detector(self._detector, inp, frame_idx, img_path)
                    self._save_frame_detections(frame_det)
                    detected_count += 1

                frame_cache[frame_idx] = frame_det

                # Emit every window whose required frames are all ready.
                while next_win_pos < len(self.windows):
                    w_indices = self.windows[next_win_pos]
                    if not all(idx in frame_cache for idx in w_indices):
                        break
                    w_dets = [frame_cache[idx] for idx in w_indices]
                    task = WindowTask(
                        window_idx=next_win_pos,
                        frame_indices=w_indices,
                        frame_detections=w_dets,
                    )
                    if not _put_with_cancel(self.out_q, task, self.error_event):
                        return
                    next_win_pos += 1
                    windows_in_chunk += 1

                    # Evict frames older than the earliest frame needed by any future window.
                    if next_win_pos < len(self.windows):
                        min_keep = min(self.windows[next_win_pos])
                        stale = [k for k in frame_cache if k < min_keep]
                    else:
                        stale = list(frame_cache.keys())
                    for k in stale:
                        del frame_cache[k]

                    # In low-VRAM mode, release CountAnything after each window chunk so Pi3X fits.
                    if (
                        self.handover is not None
                        and self.handover.enabled
                        and windows_in_chunk >= chunk_limit
                        and next_win_pos < len(self.windows)
                    ):
                        self._unload_detector()
                        if not _put_with_cancel(self.out_q, _GPU_YIELD, self.error_event):
                            return
                        windows_in_chunk = 0
                        self.handover.handoff("pi3")
                        if not self.handover.wait_turn("detect"):
                            return

            self.stats["frames_detected"] = detected_count
            self.stats["frames_cached"] = cached_count
            self.stats["detect_seconds"] = time.perf_counter() - t_start
        except BaseException as exc:
            logger.exception("FrameDetectWorker error: %s", exc)
            with self.errors_lock:
                self.errors.append((self.name, exc))
            self.error_event.set()
        finally:
            self._unload_detector()
            if self.handover is not None:
                self.handover.handoff("pi3")
                self.handover.wake_all()
            _send_sentinel(self.out_q, self.error_event)

    @staticmethod
    def _call_detector(
        detector: Any,
        inp: Any,
        frame_idx: int,
        img_path: Path,
    ) -> FrameDetections:
        frame_det = detector.detect_image(inp, frame_idx=frame_idx)
        if not frame_det.image_path:
            frame_det.image_path = str(img_path)
        if not frame_det.stem:
            frame_det.stem = img_path.stem
        frame_det.frame_idx = frame_idx
        return frame_det


class Pi3Worker(threading.Thread):
    """Stage 2: Run Pi3X visual geometry per 4-frame window as it arrives."""

    def __init__(
        self,
        in_q: queue.Queue,
        out_q: queue.Queue,
        cfg: PipelineConfig,
        scheduler: GPUScheduler,
        error_event: threading.Event,
        errors: List[Tuple[str, BaseException]],
        errors_lock: threading.Lock,
        components: PipelineComponents,
        stats: Dict[str, Any],
        handover: Optional[_GpuHandover] = None,
    ) -> None:
        super().__init__(name="pi3-worker", daemon=True)
        self.in_q = in_q
        self.out_q = out_q
        self.cfg = cfg
        self.scheduler = scheduler
        self.error_event = error_event
        self.errors = errors
        self.errors_lock = errors_lock
        self.components = components
        self.stats = stats
        self.handover = handover

    def _build_pi3(self) -> Any:
        if self.components.pi3_factory is not None:
            return self.components.pi3_factory(self.cfg)
        from mv_manhole.geometry import Pi3Runner, install_svd_cpu_fallback

        install_svd_cpu_fallback()
        try:
            return Pi3Runner(self.cfg.pi3)
        except TypeError:
            return Pi3Runner(device=self.cfg.pi3.device, max_size=self.cfg.pi3.max_size)

    def _save_window_geometry(self, geom: WindowGeometry) -> None:
        if not self.cfg.save_intermediate or not self.cfg.output_dir:
            return
        win_dir = Path(self.cfg.output_dir) / "windows" / f"win_{geom.window_idx:04d}"
        for s, pose_T, ptmap in zip(geom.stems, geom.poses_c2w, geom.point_maps):
            frame_dir = win_dir / s
            frame_dir.mkdir(parents=True, exist_ok=True)
            np.save(frame_dir / "pose_T.npy", pose_T)
            np.save(frame_dir / "point_map_X.npy", ptmap)

    @staticmethod
    def _unpack_pi3_output(
        raw: Any,
        task: WindowTask,
    ) -> WindowGeometry:
        if isinstance(raw, WindowGeometry):
            return raw
        if isinstance(raw, tuple) and len(raw) >= 2:
            poses, ptmaps = raw[0], raw[1]
            return WindowGeometry(
                window_idx=task.window_idx,
                frame_indices=list(task.frame_indices),
                stems=[fd.stem for fd in task.frame_detections],
                poses_c2w=list(poses),
                point_maps=list(ptmaps),
            )
        raise TypeError(f"Unsupported Pi3Runner.run return type: {type(raw).__name__}")

    def run(self) -> None:
        t_start = time.perf_counter()
        pi3 = None
        processed_windows = 0

        def _unload_pi3() -> None:
            nonlocal pi3
            if pi3 is not None and hasattr(pi3, "close"):
                try:
                    pi3.close()
                except Exception:
                    pass
            pi3 = None

        try:
            while not self.error_event.is_set():
                ok, task = _get_with_cancel(self.in_q, self.error_event)
                if not ok or task is None:
                    break
                if task is _GPU_YIELD:
                    _unload_pi3()
                    if self.handover is not None:
                        self.handover.handoff("detect")
                    continue

                if self.handover is not None and not self.handover.wait_turn("pi3"):
                    break

                if pi3 is None:
                    with self.scheduler.stage_context("pi3", self.cfg.pi3.device):
                        pi3 = self._build_pi3()

                images_rgb: List[np.ndarray] = []
                for fd in task.frame_detections:
                    bgr = cv2.imread(fd.image_path, cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise FileNotFoundError(f"Pi3 cannot read image: {fd.image_path}")
                    images_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

                with self.scheduler.stage_context("pi3", self.cfg.pi3.device):
                    if hasattr(pi3, "run_window"):
                        raw = pi3.run_window(
                            task.window_idx,
                            task.frame_indices,
                            [fd.stem for fd in task.frame_detections],
                            images_rgb,
                        )
                    else:
                        raw = pi3.run(images_rgb)

                geom = self._unpack_pi3_output(raw, task)
                self._save_window_geometry(geom)

                processed_windows += 1
                if not _put_with_cancel(
                    self.out_q, Pi3WindowResult(task, geom), self.error_event
                ):
                    break

            self.stats["windows_pi3"] = processed_windows
            self.stats["pi3_seconds"] = time.perf_counter() - t_start
        except BaseException as exc:
            logger.exception("Pi3Worker error: %s", exc)
            with self.errors_lock:
                self.errors.append((self.name, exc))
            self.error_event.set()
        finally:
            _unload_pi3()
            if self.handover is not None:
                self.handover.handoff("detect")
                self.handover.wake_all()
            _send_sentinel(self.out_q, self.error_event)


class AssocGeorefMergeWorker(threading.Thread):
    """Stage 3 (CPU): Within-window DBSCAN, Sim(3) GNSS georef, and cross-window merge."""

    def __init__(
        self,
        in_q: queue.Queue,
        out_q: queue.Queue,
        windows: Sequence[List[int]],
        cfg: PipelineConfig,
        error_event: threading.Event,
        errors: List[Tuple[str, BaseException]],
        errors_lock: threading.Lock,
        components: PipelineComponents,
        stats: Dict[str, Any],
        assets_sink: List[MergedAsset],
    ) -> None:
        super().__init__(name="assoc-merge-worker", daemon=True)
        self.in_q = in_q
        self.out_q = out_q
        self.windows = [list(w) for w in windows]
        self.cfg = cfg
        self.error_event = error_event
        self.errors = errors
        self.errors_lock = errors_lock
        self.components = components
        self.stats = stats
        self.assets_sink = assets_sink
        self._img_cache = _BoundedImageCache(maxsize=cfg.window_size + cfg.stride + 2)

    def _load_gps(self) -> Tuple[Optional[Dict[str, Tuple[float, float, float]]], Optional[Tuple[float, float, float]]]:
        gps_path = self.cfg.georef.gps_path
        if not gps_path:
            return None, None
        if self.components.gps_loader_fn is not None:
            loaded = self.components.gps_loader_fn(gps_path)
            return self._normalize_gps_table(loaded)
        from mv_manhole.geo_utils import load_gps_file

        loaded = load_gps_file(gps_path)
        return self._normalize_gps_table(loaded)

    @staticmethod
    def _normalize_gps_table(
        loaded: Any,
    ) -> Tuple[Dict[str, Any], Tuple[float, float, float]]:
        if isinstance(loaded, tuple) and len(loaded) == 2:
            gps_map, ref = loaded
            return gps_map, ref
        if isinstance(loaded, dict):
            if not loaded:
                raise ValueError("Loaded GPS table is empty")
            first_key = sorted(loaded.keys())[0]
            first = loaded[first_key]
            if isinstance(first, dict):
                ref = (
                    float(first["lat"]),
                    float(first["lon"]),
                    float(first.get("abs_alt", first.get("alt", 0.0))),
                )
                return loaded, ref
            return loaded, (float(first[0]), float(first[1]), float(first[2]))
        raise TypeError(f"Unsupported GPS loader return type: {type(loaded).__name__}")

    def _associate_window(self, task: WindowTask, geom: WindowGeometry) -> List[LocalCluster]:
        if self.components.associate_window_fn is not None:
            return self.components.associate_window_fn(task, geom, self.cfg.assoc)
        from mv_manhole.association import associate_window

        return associate_window(task.frame_detections, geom, self.cfg.assoc)

    def _build_merger(self) -> Any:
        if self.components.merger_factory is not None:
            return self.components.merger_factory(self.cfg)
        from mv_manhole.association import CrossWindowMerger

        return CrossWindowMerger(self.cfg.assoc)

    def _georef_window(
        self,
        geom: WindowGeometry,
        clusters: Sequence[LocalCluster],
        gps_map: Dict[str, Tuple[float, float, float]],
        ref_lla: Tuple[float, float, float],
    ) -> Dict[int, np.ndarray]:
        if not clusters:
            return {}
        if self.components.georef_window_fn is not None:
            return self.components.georef_window_fn(geom, clusters, gps_map, ref_lla, self.cfg.georef)
        from mv_manhole.georef import georeference_window_clusters

        return georeference_window_clusters(
            geom=geom,
            clusters=list(clusters),
            gps_records=gps_map,
            ref_lla=ref_lla,
            cfg=self.cfg.georef,
        )

    def _enu_to_wgs84(
        self,
        enu: np.ndarray,
        ref_lla: Tuple[float, float, float],
    ) -> Tuple[float, float, float]:
        if self.components.enu_to_gps_fn is not None:
            return self.components.enu_to_gps_fn(enu, ref_lla)
        from mv_manhole.geo_utils import enu_to_gps

        return enu_to_gps(float(enu[0]), float(enu[1]), float(enu[2]), ref_lla[0], ref_lla[1], ref_lla[2])

    def _crop_roi(
        self,
        img_bgr: np.ndarray,
        bbox: Tuple[float, float, float, float],
    ) -> Optional[np.ndarray]:
        pad = self.cfg.assoc.roi_padding
        max_side = self.cfg.assoc.roi_max_side
        if self.components.crop_roi_fn is not None:
            return self.components.crop_roi_fn(img_bgr, bbox, pad, max_side)
        from mv_manhole.association import extract_roi_bbox

        res = extract_roi_bbox(img_bgr, bbox, padding=pad, max_side=max_side)
        if isinstance(res, dict):
            return res.get("roi_bgr")
        return res

    def _finalize_and_emit(
        self,
        asset: MergedAsset,
        ref_lla: Optional[Tuple[float, float, float]],
    ) -> bool:
        if asset.enu_coords and asset.mean_enu is None:
            asset.mean_enu = np.mean(np.stack(asset.enu_coords, axis=0), axis=0)
        if asset.mean_enu is not None and ref_lla is not None and asset.latitude is None:
            lat, lon, alt = self._enu_to_wgs84(asset.mean_enu, ref_lla)
            asset.latitude = float(lat)
            asset.longitude = float(lon)
            asset.altitude = float(alt)

        roi_images: List[np.ndarray] = []
        roi_paths: List[str] = []
        asset_dir: Optional[Path] = None
        if self.cfg.save_rois and self.cfg.output_dir:
            asset_dir = Path(self.cfg.output_dir) / "assets" / f"asset_{asset.asset_id:04d}"
            asset_dir.mkdir(parents=True, exist_ok=True)

        # Deduplicate by frame_idx as an extra safety guard while preserving order.
        seen_frames = set()
        dedup_obs: List[ObservationRecord] = []
        for obs in sorted(asset.observations, key=lambda o: (o.frame_idx, -o.score)):
            if obs.frame_idx in seen_frames:
                continue
            seen_frames.add(obs.frame_idx)
            dedup_obs.append(obs)
        asset.observations = dedup_obs

        for obs in asset.observations:
            img_bgr = self._img_cache.get(obs.image_path)
            roi_bgr = self._crop_roi(img_bgr, obs.bbox)
            if roi_bgr is None or roi_bgr.size == 0:
                continue
            roi_images.append(roi_bgr)
            if asset_dir is not None:
                roi_path = asset_dir / f"{obs.stem}.jpg"
                cv2.imwrite(str(roi_path), roi_bgr)
                roi_paths.append(str(roi_path))

        self.assets_sink.append(asset)
        task = FinalizedAssetTask(asset=asset, roi_images=roi_images, roi_paths=roi_paths)
        return _put_with_cancel(self.out_q, task, self.error_event)

    def run(self) -> None:
        t_start = time.perf_counter()
        finalized_count = 0

        try:
            gps_map, ref_lla = self._load_gps()
            merger = self._build_merger()

            while not self.error_event.is_set():
                ok, item = _get_with_cancel(self.in_q, self.error_event)
                if not ok or item is None:
                    break

                result: Pi3WindowResult = item
                task = result.window_task
                geom = result.geometry

                clusters = self._associate_window(task, geom)
                enu_by_cluster: Dict[int, np.ndarray] = {}
                if gps_map is not None and ref_lla is not None and clusters:
                    enu_by_cluster = self._georef_window(geom, clusters, gps_map, ref_lla)

                next_win_idx = task.window_idx + 1
                next_window_start = (
                    self.windows[next_win_idx][0]
                    if next_win_idx < len(self.windows)
                    else (max(task.frame_indices) + 1)
                )

                ready_assets: List[MergedAsset] = merger.advance_window(
                    window_idx=task.window_idx,
                    local_clusters=clusters,
                    enu_by_cluster=enu_by_cluster,
                    next_window_start=next_window_start,
                )
                for asset in ready_assets:
                    if not self._finalize_and_emit(asset, ref_lla):
                        return
                    finalized_count += 1

            if not self.error_event.is_set():
                for asset in merger.flush_all():
                    if not self._finalize_and_emit(asset, ref_lla):
                        return
                    finalized_count += 1

            self.stats["assets_merged"] = finalized_count
            self.stats["assoc_seconds"] = time.perf_counter() - t_start
        except BaseException as exc:
            logger.exception("AssocGeorefMergeWorker error: %s", exc)
            with self.errors_lock:
                self.errors.append((self.name, exc))
            self.error_event.set()
        finally:
            _send_sentinel(self.out_q, self.error_event)


class DiagnosisWorker(threading.Thread):
    """Stage 4: Stream finalized MergedAssets through multi-view diagnosis and export."""

    def __init__(
        self,
        in_q: queue.Queue,
        cfg: PipelineConfig,
        scheduler: GPUScheduler,
        error_event: threading.Event,
        errors: List[Tuple[str, BaseException]],
        errors_lock: threading.Lock,
        components: PipelineComponents,
        stats: Dict[str, Any],
        records_sink: List[AssetDiagnosisRecord],
    ) -> None:
        super().__init__(name="diagnosis-worker", daemon=True)
        self.in_q = in_q
        self.cfg = cfg
        self.scheduler = scheduler
        self.error_event = error_event
        self.errors = errors
        self.errors_lock = errors_lock
        self.components = components
        self.stats = stats
        self.records_sink = records_sink

    def _build_predictor(self) -> Any:
        if self.components.skip_diagnosis:
            return None
        if self.components.diagnosis_factory is not None:
            return self.components.diagnosis_factory(self.cfg)
        from mv_manhole.diagnosis import MultiViewDiagnosisPredictor

        return MultiViewDiagnosisPredictor(self.cfg.diagnosis)

    @staticmethod
    def _normalize_prediction(raw: Dict[str, Any]) -> Tuple[int, str, float, Dict[str, float]]:
        cond_id = int(
            raw.get("condition_id", raw.get("pred_class", raw.get("class_id", -1)))
        )
        probs_raw = raw.get("probabilities", {})
        if isinstance(probs_raw, dict):
            probs = {str(k): float(v) for k, v in probs_raw.items()}
        elif isinstance(probs_raw, (list, tuple, np.ndarray)):
            probs = {
                CONDITION_LABELS[i] if i < len(CONDITION_LABELS) else str(i): float(v)
                for i, v in enumerate(probs_raw)
            }
        else:
            probs = {}

        if "condition_label" in raw:
            label = str(raw["condition_label"])
        elif "prediction" in raw:
            label = str(raw["prediction"])
        elif 0 <= cond_id < len(CONDITION_LABELS):
            label = CONDITION_LABELS[cond_id]
        else:
            label = "unknown"

        if "confidence" in raw:
            conf = float(raw["confidence"])
        elif probs:
            conf = float(max(probs.values()))
        else:
            conf = 0.0
        return cond_id, label, conf, probs

    def _make_record(self, task: FinalizedAssetTask, predictor: Any) -> AssetDiagnosisRecord:
        asset = task.asset
        if predictor is None or not task.roi_images:
            cond_id = -1
            label = "unclassified"
            conf = 0.0
            probs: Dict[str, float] = {}
        else:
            with self.scheduler.stage_context("diagnosis", self.cfg.diagnosis.device):
                raw = predictor.predict_rois(task.roi_images)
            cond_id, label, conf, probs = self._normalize_prediction(raw)

        enu_E = float(asset.mean_enu[0]) if asset.mean_enu is not None else None
        enu_N = float(asset.mean_enu[1]) if asset.mean_enu is not None else None
        enu_U = float(asset.mean_enu[2]) if asset.mean_enu is not None else None

        return AssetDiagnosisRecord(
            asset_id=asset.asset_id,
            condition_id=cond_id,
            condition_label=label,
            confidence=conf,
            probabilities=probs,
            num_views=len(asset.observations),
            frames=[obs.stem for obs in asset.observations],
            latitude=asset.latitude,
            longitude=asset.longitude,
            altitude=asset.altitude,
            enu_E=enu_E,
            enu_N=enu_N,
            enu_U=enu_U,
            roi_paths=list(task.roi_paths),
        )

    def _write_final_exports(self, records: Sequence[AssetDiagnosisRecord]) -> None:
        if not self.cfg.output_dir:
            return
        out_dir = Path(self.cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. JSON summary
        with (out_dir / "assets_diagnosis.json").open("w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in records], f, indent=2, ensure_ascii=False)

        # 2. CSV summary
        csv_fields = [
            "asset_id",
            "condition_id",
            "condition_label",
            "confidence",
            "num_views",
            "frames",
            "latitude",
            "longitude",
            "altitude",
            "enu_E",
            "enu_N",
            "enu_U",
            "roi_paths",
        ]
        with (out_dir / "assets_diagnosis.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for r in records:
                writer.writerow({
                    "asset_id": r.asset_id,
                    "condition_id": r.condition_id,
                    "condition_label": r.condition_label,
                    "confidence": f"{r.confidence:.4f}",
                    "num_views": r.num_views,
                    "frames": ";".join(r.frames),
                    "latitude": r.latitude if r.latitude is not None else "",
                    "longitude": r.longitude if r.longitude is not None else "",
                    "altitude": r.altitude if r.altitude is not None else "",
                    "enu_E": f"{r.enu_E:.4f}" if r.enu_E is not None else "",
                    "enu_N": f"{r.enu_N:.4f}" if r.enu_N is not None else "",
                    "enu_U": f"{r.enu_U:.4f}" if r.enu_U is not None else "",
                    "roi_paths": ";".join(r.roi_paths),
                })

        # 3. GeoJSON summary
        features = []
        for r in records:
            if r.longitude is not None and r.latitude is not None:
                coords: List[float] = [r.longitude, r.latitude]
                if r.altitude is not None:
                    coords.append(r.altitude)
                geometry: Optional[Dict[str, Any]] = {
                    "type": "Point",
                    "coordinates": coords,
                }
            else:
                geometry = None
            props = r.to_dict()
            features.append({
                "type": "Feature",
                "geometry": geometry,
                "properties": props,
            })
        geojson = {"type": "FeatureCollection", "features": features}
        with (out_dir / "assets_diagnosis.geojson").open("w", encoding="utf-8") as f:
            json.dump(geojson, f, indent=2, ensure_ascii=False)

        # 4. Asset manifest for standalone diagnosis / labeling scripts
        manifest = [
            {
                "asset_id": r.asset_id,
                "asset_dir": str(Path(r.roi_paths[0]).parent) if r.roi_paths else "",
                "num_views": r.num_views,
                "frames": r.frames,
                "roi_paths": r.roi_paths,
            }
            for r in records
        ]
        with (out_dir / "asset_manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    def run(self) -> None:
        t_start = time.perf_counter()
        predictor = None
        jsonl_file = None

        try:
            if self.cfg.output_dir:
                out_dir = Path(self.cfg.output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                jsonl_file = (out_dir / "assets_diagnosis.jsonl").open("w", encoding="utf-8")

            while not self.error_event.is_set():
                ok, task = _get_with_cancel(self.in_q, self.error_event)
                if not ok or task is None:
                    break

                if predictor is None and not self.components.skip_diagnosis:
                    with self.scheduler.stage_context("diagnosis", self.cfg.diagnosis.device):
                        predictor = self._build_predictor()

                record = self._make_record(task, predictor)
                self.records_sink.append(record)

                if jsonl_file is not None:
                    jsonl_file.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
                    jsonl_file.flush()

            if not self.error_event.is_set():
                self._write_final_exports(self.records_sink)

            self.stats["assets_diagnosed"] = len(self.records_sink)
            self.stats["diagnosis_seconds"] = time.perf_counter() - t_start
        except BaseException as exc:
            logger.exception("DiagnosisWorker error: %s", exc)
            with self.errors_lock:
                self.errors.append((self.name, exc))
            self.error_event.set()
        finally:
            if jsonl_file is not None:
                jsonl_file.close()
            if predictor is not None and hasattr(predictor, "close"):
                try:
                    predictor.close()
                except Exception:
                    pass


class StreamingInspectionPipeline:
    """Orchestrates the 4-stage streaming UAV manhole cover inspection pipeline."""

    def __init__(
        self,
        cfg: PipelineConfig,
        components: Optional[PipelineComponents] = None,
    ) -> None:
        self.cfg = cfg
        self.components = components or PipelineComponents()

    def _resolve_low_vram(self) -> Tuple[bool, Optional[float]]:
        """Determine whether Detect and Pi3 must swap GPU residency between chunks."""
        mode = str(getattr(self.cfg, "low_vram", "auto")).strip().lower()
        if mode in {"false", "0", "no", "off"}:
            return False, None
        det_dev = GPUScheduler.normalize_device(self.cfg.detect.device)
        pi3_dev = GPUScheduler.normalize_device(self.cfg.pi3.device)
        same_cuda = det_dev.startswith("cuda") and det_dev == pi3_dev
        total_gb: Optional[float] = None
        if same_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    props = torch.cuda.get_device_properties(det_dev)
                    total_gb = props.total_memory / (1024 ** 3)
            except Exception:
                total_gb = None
        if mode in {"true", "1", "yes", "on"}:
            return True, total_gb
        # Auto mode: trigger when Detect & Pi3 share a CUDA GPU with <14 GiB VRAM (e.g., 8 GB RTX 4060).
        if same_cuda and total_gb is not None and total_gb < 14.0:
            return True, total_gb
        return False, total_gb

    def run(self) -> PipelineResult:
        """Execute all 4 streaming threads until completion or first failure."""
        t0 = time.perf_counter()
        try:
            from mv_manhole.geometry import install_svd_cpu_fallback

            install_svd_cpu_fallback()
        except ImportError:
            pass

        image_paths = list_images(self.cfg.input_dir)
        windows = compute_windows(
            num_frames=len(image_paths),
            window_size=self.cfg.window_size,
            stride=self.cfg.stride,
        )

        eff_cfg = copy.deepcopy(self.cfg)
        low_vram, total_gb = self._resolve_low_vram()
        if low_vram:
            det_dev = GPUScheduler.normalize_device(eff_cfg.detect.device)
            diag_dev = GPUScheduler.normalize_device(eff_cfg.diagnosis.device)
            if diag_dev == det_dev and not self.components.skip_diagnosis:
                eff_cfg.diagnosis.device = "cpu"
            vram_str = f"{total_gb:.2f} GiB" if total_gb is not None else "forced"
            logger.info(
                "Low-VRAM mode enabled (%s): swapping Detect/Pi3 residency every %d window(s); diagnosis device=%s",
                vram_str,
                max(1, eff_cfg.low_vram_chunk_windows),
                eff_cfg.diagnosis.device,
            )

        if eff_cfg.output_dir:
            Path(eff_cfg.output_dir).mkdir(parents=True, exist_ok=True)

        chunk_win = max(1, int(getattr(eff_cfg, "low_vram_chunk_windows", 4)))
        q_pi3_size = max(chunk_win + 2, eff_cfg.pi3_queue_maxsize) if low_vram else max(
            1, min(eff_cfg.pi3_queue_maxsize, eff_cfg.pipeline_depth)
        )
        q_pi3: queue.Queue = queue.Queue(maxsize=q_pi3_size)
        q_assoc: queue.Queue = queue.Queue(maxsize=max(1, eff_cfg.detect_queue_maxsize))
        q_diag: queue.Queue = queue.Queue(maxsize=max(1, eff_cfg.diag_queue_maxsize))

        scheduler = GPUScheduler(gpu_overlap=eff_cfg.gpu_overlap and not low_vram)
        error_event = threading.Event()
        handover = _GpuHandover(enabled=low_vram, error_event=error_event)
        errors: List[Tuple[str, BaseException]] = []
        errors_lock = threading.Lock()
        stats: Dict[str, Any] = {
            "num_images": len(image_paths),
            "num_windows": len(windows),
            "low_vram": low_vram,
        }
        assets_sink: List[MergedAsset] = []
        records_sink: List[AssetDiagnosisRecord] = []

        t_detect = FrameDetectWorker(
            image_paths=image_paths,
            windows=windows,
            out_q=q_pi3,
            cfg=eff_cfg,
            scheduler=scheduler,
            error_event=error_event,
            errors=errors,
            errors_lock=errors_lock,
            components=self.components,
            stats=stats,
            handover=handover,
        )
        t_pi3 = Pi3Worker(
            in_q=q_pi3,
            out_q=q_assoc,
            cfg=eff_cfg,
            scheduler=scheduler,
            error_event=error_event,
            errors=errors,
            errors_lock=errors_lock,
            components=self.components,
            stats=stats,
            handover=handover,
        )
        t_assoc = AssocGeorefMergeWorker(
            in_q=q_assoc,
            out_q=q_diag,
            windows=windows,
            cfg=eff_cfg,
            error_event=error_event,
            errors=errors,
            errors_lock=errors_lock,
            components=self.components,
            stats=stats,
            assets_sink=assets_sink,
        )
        t_diag = DiagnosisWorker(
            in_q=q_diag,
            cfg=eff_cfg,
            scheduler=scheduler,
            error_event=error_event,
            errors=errors,
            errors_lock=errors_lock,
            components=self.components,
            stats=stats,
            records_sink=records_sink,
        )

        workers = [t_detect, t_pi3, t_assoc, t_diag]
        for w in workers:
            w.start()
        for w in workers:
            w.join()

        if error_event.is_set() or errors:
            details = "; ".join(f"{name}: {exc}" for name, exc in errors) or "unknown error"
            raise PipelineError(f"Streaming pipeline failed: {details}", worker_errors=errors)

        if eff_cfg.output_dir and getattr(eff_cfg, "save_annotated", True):
            from mv_manhole.visualize import render_annotated_images, save_asset_observations_index

            if eff_cfg.save_intermediate:
                save_asset_observations_index(assets_sink, eff_cfg.output_dir)
            rendered = render_annotated_images(
                assets=assets_sink,
                records=records_sink,
                output_dir=eff_cfg.output_dir,
                image_paths=image_paths,
                save_asset_sheets=bool(eff_cfg.save_rois),
            )
            stats["annotated_images"] = len(rendered["annotated_images"])
            stats["annotated_assets"] = len(rendered["annotated_assets"])

        stats["total_seconds"] = time.perf_counter() - t0

        return PipelineResult(
            records=records_sink,
            assets=assets_sink,
            stats=stats,
            output_dir=self.cfg.output_dir,
        )
