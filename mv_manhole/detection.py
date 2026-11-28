"""Candidate observation extraction (paper Sec. 3.2).

A text-guided detector (Count Anything, SAM3-based) is run on overlapping
tiles of every UAV frame and a *cross-tile consistency filter* keeps only
reliable candidates:

1. Tile-level boxes are mapped back to source-image coordinates and sorted by
   confidence.
2. Candidates whose centroids lie within ``d_merge`` pixels of a group seed are
   greedily assigned to the same observation group.
3. For every group ``n_j`` (number of distinct supporting tiles) and the
   maximum confidence are recorded. The group is retained iff
   ``n_j >= 2`` or (``n_j == 1`` and ``max_score >= 0.8``).  The *same* rule is
   applied in the image interior and in the image-border region (there is no
   border bypass).
4. The retained centroid is the confidence-weighted mean of the group
   centroids; the retained box is the highest-confidence box of the group.

The heavy model lives in :class:`CountAnythingDetector`, which loads weights
once and serialises GPU inference behind a lock, so one instance can be shared
by pipeline threads. Geometry (tiling) and the consistency filter are plain
functions that need neither torch nor a GPU.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import queue
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence, Tuple, TypeVar, Union

from PIL import Image

from mv_manhole.config import DetectConfig
from mv_manhole.types import Detection, FrameDetections

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
SAM3_RESOLUTION = 1008
ENV_COUNT_ANYTHING_DIR = "COUNT_ANYTHING_DIR"
ENV_COUNT_ANYTHING_CKPT = "COUNT_ANYTHING_CKPT"
_REPO_ROOT = Path(__file__).resolve().parents[1]
T = TypeVar("T")

ImageLike = Union[str, os.PathLike, Image.Image]


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class Tile:
    """One crop of the source image; ``(x, y)`` is its top-left corner."""

    tile_id: int
    x: int
    y: int
    image: Image.Image


@dataclass
class RawCandidate:
    """Tile-level detection already mapped to source-image coordinates."""

    cx: float
    cy: float
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    tile_id: int


@dataclass
class PreparedImage:
    """Image decoded and tiled on the CPU, ready for :meth:`detect_prepared`."""

    image_path: str
    stem: str
    width: int
    height: int
    tiles: List[Tile]


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
def list_images(input_dir: Union[str, os.PathLike]) -> List[str]:
    """Return sorted image file paths directly inside ``input_dir``."""
    root = Path(input_dir)
    return sorted(str(p) for p in root.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def resolve_count_anything(cfg: DetectConfig) -> Tuple[Path, Path]:
    """Locate the Count Anything repository and checkpoint.

    Search order for the repository: ``cfg.count_anything_dir`` →
    ``$COUNT_ANYTHING_DIR`` → ``<repo>/third_party/count-anything`` →
    ``<repo>/count-anything`` → ``<repo>/../count-anything``.
    The checkpoint is ``cfg.ckpt_path`` → ``$COUNT_ANYTHING_CKPT`` →
    ``<dir>/checkpoints/count_anything.pt``.

    Raises:
        FileNotFoundError: with a message listing everything that was tried.
    """
    explicit = [cfg.count_anything_dir, os.environ.get(ENV_COUNT_ANYTHING_DIR, "")]
    defaults = [_REPO_ROOT / "third_party" / "count-anything",
                _REPO_ROOT / "count-anything",
                _REPO_ROOT.parent / "count-anything"]
    candidates = [Path(p).expanduser() for p in explicit if p] + defaults
    ca_dir = next((p for p in candidates if (p / "count_anything").is_dir()), None)
    if ca_dir is None:
        tried = "\n  ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            "Count Anything repository not found (expected a folder containing "
            "'count_anything/'). Set DetectConfig.count_anything_dir or "
            f"${ENV_COUNT_ANYTHING_DIR}. Tried:\n  {tried}")

    ckpt_candidates = [Path(p).expanduser() for p in
                       (cfg.ckpt_path, os.environ.get(ENV_COUNT_ANYTHING_CKPT, "")) if p]
    ckpt_candidates.extend([
        _REPO_ROOT / "weights" / "count_anything" / "count_anything.pt",
        _REPO_ROOT / "weights" / "count_anything.pt",
        ca_dir / "checkpoints" / "count_anything.pt",
    ])
    ckpt = next((p for p in ckpt_candidates if p.is_file()), None)
    if ckpt is None:
        tried = "\n  ".join(str(p) for p in ckpt_candidates)
        raise FileNotFoundError(
            "Count Anything checkpoint not found. Set DetectConfig.ckpt_path or "
            f"${ENV_COUNT_ANYTHING_CKPT}. Tried:\n  {tried}")
    return ca_dir.resolve(), ckpt.resolve()


# ---------------------------------------------------------------------------
# Tiling
# ---------------------------------------------------------------------------
def generate_starts(length: int, tile: int, overlap: float) -> List[int]:
    """Top-left offsets of overlapping windows along one axis.

    The stride is ``tile * (1 - overlap)`` and the last window is shifted back
    so the image border is always fully covered.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if length <= tile:
        return [0]
    stride = max(1, int(tile * (1.0 - overlap)))
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def tile_image(image: Image.Image, tile_size: int = 1200, overlap: float = 0.4) -> List[Tile]:
    """Cut ``image`` into overlapping square tiles (row-major ``tile_id``).

    Tiles are clamped to the image bounds (no black padding). This is pure CPU
    work, so it can be prefetched while the GPU processes the previous frame.
    """
    width, height = image.size
    xs = generate_starts(width, tile_size, overlap)
    ys = generate_starts(height, tile_size, overlap)
    tiles: List[Tile] = []
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            box = (x, y, min(x + tile_size, width), min(y + tile_size, height))
            tiles.append(Tile(yi * len(xs) + xi, x, y, image.crop(box)))
    return tiles


# ---------------------------------------------------------------------------
# Cross-tile consistency filter (pure function)
# ---------------------------------------------------------------------------
def cross_tile_filter(candidates: Sequence[RawCandidate], cfg: DetectConfig) -> List[Detection]:
    """Group tile-level candidates and keep the reliable ones.

    Implements Sec. 3.2 verbatim: greedy grouping in descending-score order with
    centroid distance ``<= cfg.merge_dist``; keep a group iff
    ``n_j >= cfg.cross_tile_min`` or ``max_score >= cfg.high_score_thresh``.
    The rule is position-independent (identical for interior and border).
    """
    ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
    used = [False] * len(ordered)
    kept: List[Detection] = []
    for i, seed in enumerate(ordered):
        if used[i]:
            continue
        group = [seed]
        used[i] = True
        for j in range(i + 1, len(ordered)):
            if not used[j] and math.hypot(seed.cx - ordered[j].cx,
                                          seed.cy - ordered[j].cy) <= cfg.merge_dist:
                group.append(ordered[j])
                used[j] = True

        n_tiles = len({c.tile_id for c in group})
        best = group[0]  # highest score: groups inherit descending order
        if not (n_tiles >= cfg.cross_tile_min or best.score >= cfg.high_score_thresh):
            continue
        weight = sum(c.score for c in group)
        if weight <= 0.0:
            cx = sum(c.cx for c in group) / len(group)
            cy = sum(c.cy for c in group) / len(group)
        else:
            cx = sum(c.cx * c.score for c in group) / weight
            cy = sum(c.cy * c.score for c in group) / weight
        kept.append(Detection(cx=cx, cy=cy, x1=best.x1, y1=best.y1, x2=best.x2, y2=best.y2,
                              score=best.score, n_tiles=n_tiles))
    return kept


# ---------------------------------------------------------------------------
# Prefetching
# ---------------------------------------------------------------------------
def prefetch(items: Iterable[Any], fn: Callable[[Any], T], depth: int = 2) -> Iterator[T]:
    """Yield ``fn(item)`` computed by a background thread, at most ``depth`` ahead.

    Intended for ``prefetch(paths, detector.prepare_image)`` so JPEG decoding and
    tiling overlap with GPU inference. Exceptions are re-raised in the consumer;
    abandoning the iterator early stops the worker.
    """
    out: "queue.Queue[Tuple[str, Any]]" = queue.Queue(maxsize=max(1, depth))
    stop = threading.Event()

    def put(msg: Tuple[str, Any]) -> bool:
        while not stop.is_set():
            try:
                out.put(msg, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def worker() -> None:
        try:
            for item in items:
                if not put(("item", fn(item))):
                    return
            put(("end", None))
        except BaseException as exc:  # propagate to the consumer thread
            put(("error", exc))

    thread = threading.Thread(target=worker, name="detect-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            kind, payload = out.get()
            if kind == "end":
                return
            if kind == "error":
                raise payload
            yield payload
    finally:
        stop.set()


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
class CountAnythingDetector:
    """Count Anything (SAM3) detector with sliding window + consistency filter.

    The model is loaded lazily, exactly once, and every forward pass is
    serialised by an internal lock, so the instance is safe to share between
    threads. ``processor`` may be injected (any object exposing
    ``confidence_threshold``, ``set_image(img, state=...)`` and
    ``set_text_prompt(prompt, state)`` returning a dict with ``boxes``/``scores``)
    which keeps unit tests free of GPU and checkpoints.
    """

    def __init__(self, cfg: Optional[DetectConfig] = None, processor: Any = None) -> None:
        self.cfg = cfg or DetectConfig()
        self._sliding = bool(getattr(self.cfg, "sliding", True))
        self._processor = processor
        self._lock = threading.RLock()

    # -- model ---------------------------------------------------------------
    def load(self) -> "CountAnythingDetector":
        """Load Count Anything once (idempotent, thread-safe)."""
        with self._lock:
            if self._processor is None:
                self._processor = self._build_processor()
        return self

    def _build_processor(self) -> Any:
        import torch

        # Guard cuSOLVER state before CountAnything/SAM3 CUDA init (prevents Pi3X torch.svd crashes).
        try:
            from mv_manhole.geometry import install_svd_cpu_fallback

            install_svd_cpu_fallback()
        except ImportError:
            pass

        ca_dir, ckpt = resolve_count_anything(self.cfg)
        if str(ca_dir) not in sys.path:
            sys.path.insert(0, str(ca_dir))
        try:
            from count_anything.model_builder import build_count_anything_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as exc:
            raise ImportError(
                f"Cannot import Count Anything / SAM3 from {ca_dir}: {exc}. "
                "Install its requirements (see count-anything/requirements.txt).") from exc

        device = self.cfg.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA unavailable, running Count Anything on CPU")
            device = "cpu"
        logger.info("Loading Count Anything from %s (device=%s)", ckpt, device)
        model = build_count_anything_model(device=device, eval_mode=True, checkpoint_path=str(ckpt))
        model.eval()
        return Sam3Processor(model, resolution=SAM3_RESOLUTION, device=device,
                             confidence_threshold=0.0)

    # -- CPU stage -----------------------------------------------------------
    def prepare_image(self, image: ImageLike) -> PreparedImage:
        """Decode and tile an image on the CPU (no GPU / model needed)."""
        if isinstance(image, Image.Image):
            path = str(getattr(image, "filename", "") or "")
            pil = image.convert("RGB")
        else:
            path = str(image)
            with Image.open(path) as handle:
                pil = handle.convert("RGB")
        width, height = pil.size
        tiles = (tile_image(pil, self.cfg.tile_size, self.cfg.overlap)
                 if self._sliding else [Tile(0, 0, 0, pil)])
        return PreparedImage(path, Path(path).stem if path else "", width, height, tiles)

    def unload(self) -> None:
        """Release the Count Anything model from GPU/CPU memory (idempotent)."""
        with self._lock:
            if self._processor is not None:
                del self._processor
                self._processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def close(self) -> None:
        """Alias for :meth:`unload`."""
        self.unload()

    # -- GPU stage -----------------------------------------------------------
    def _run_tile(self, tile: Tile, threshold: float) -> List[RawCandidate]:
        """Run the detector on one tile and map boxes to source coordinates."""
        proc = self._processor
        proc.confidence_threshold = threshold
        state = proc.set_image(tile.image, state={})
        state = proc.set_text_prompt(self.cfg.prompt, state)
        boxes, scores = state["boxes"], state["scores"]
        out: List[RawCandidate] = []
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = (float(v) for v in box[:4])
            x1, x2, y1, y2 = x1 + tile.x, x2 + tile.x, y1 + tile.y, y2 + tile.y
            out.append(RawCandidate((x1 + x2) / 2, (y1 + y2) / 2, x1, y1, x2, y2,
                                    float(score), tile.tile_id))
        return out

    def detect_candidates(self, tiles: Sequence[Tile]) -> List[RawCandidate]:
        """Raw tile-level candidates (before the consistency filter)."""
        self.load()
        threshold = self.cfg.per_tile_thresh if self._sliding else self.cfg.final_thresh
        candidates: List[RawCandidate] = []
        failures = 0
        last_exc: Optional[Exception] = None
        with self._lock:
            for tile in tiles:
                try:
                    candidates.extend(self._run_tile(tile, threshold))
                except Exception as exc:  # one bad tile must not kill the frame
                    failures += 1
                    last_exc = exc
                    logger.warning("tile %d at (%d,%d) failed: %s", tile.tile_id, tile.x, tile.y, exc)
        if tiles and failures == len(tiles) and last_exc is not None:
            raise RuntimeError(
                f"All {len(tiles)} tile(s) failed during CountAnything detection; last error: {last_exc}"
            ) from last_exc
        return candidates

    def detect_prepared(self, prepared: PreparedImage, frame_idx: int = 0) -> FrameDetections:
        """Detect on an already tiled image and apply the consistency filter."""
        candidates = self.detect_candidates(prepared.tiles)
        if self._sliding:
            detections = cross_tile_filter(candidates, self.cfg)
        else:
            detections = [Detection((c.x1 + c.x2) / 2, (c.y1 + c.y2) / 2, c.x1, c.y1, c.x2, c.y2,
                                    c.score, 1) for c in candidates]
        detections = [d for d in detections if d.score >= self.cfg.final_thresh]
        detections.sort(key=lambda d: d.score, reverse=True)
        return FrameDetections(frame_idx=frame_idx, stem=prepared.stem,
                               image_path=prepared.image_path, width=prepared.width,
                               height=prepared.height, detections=detections)

    def detect_image(self, image: Union[ImageLike, PreparedImage], frame_idx: int = 0) -> FrameDetections:
        """Detect manhole covers in one image (path, PIL image or prepared tiles)."""
        prepared = image if isinstance(image, PreparedImage) else self.prepare_image(image)
        return self.detect_prepared(prepared, frame_idx)

    def detect_sequence(self, image_paths: Sequence[str], prefetch_depth: int = 2) -> Iterator[FrameDetections]:
        """Detect each image once, in order, overlapping CPU tiling with inference."""
        prepared_iter = prefetch(image_paths, self.prepare_image, prefetch_depth)
        for idx, prepared in enumerate(prepared_iter):
            yield self.detect_prepared(prepared, idx)
