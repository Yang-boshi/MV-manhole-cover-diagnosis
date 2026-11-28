"""Unit tests for mv_manhole.detection (tiling, cross-tile filter, and mocked detector)."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from mv_manhole.config import DetectConfig
from mv_manhole.detection import (
    CountAnythingDetector,
    RawCandidate,
    cross_tile_filter,
    generate_starts,
    tile_image,
)
from mv_manhole.types import FrameDetections


class _FakeProcessor:
    """Deterministic fake Sam3Processor returning pre-configured boxes per tile call."""

    def __init__(self, per_call_results):
        self.confidence_threshold = 0.0
        self._results = list(per_call_results)
        self._idx = 0
        self.calls = 0

    def set_image(self, img, state=None):
        return {"img_size": img.size}

    def set_text_prompt(self, prompt, state):
        self.calls += 1
        if self._idx < len(self._results):
            boxes, scores = self._results[self._idx]
        else:
            boxes, scores = [], []
        self._idx += 1
        return {"boxes": boxes, "scores": scores}


class TestTiling(unittest.TestCase):
    def test_generate_starts_covers_border(self):
        starts = generate_starts(length=6144, tile=1200, overlap=0.4)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1], 6144 - 1200)
        # Stride is 720 px; check strictly increasing and <= stride gaps
        for a, b in zip(starts, starts[1:]):
            self.assertGreater(b, a)
            self.assertLessEqual(b - a, 720)

    def test_generate_starts_small_image(self):
        self.assertEqual(generate_starts(length=800, tile=1200, overlap=0.4), [0])

    def test_tile_image_dimensions_and_ids(self):
        img = Image.new("RGB", (2000, 1500), color=(128, 128, 128))
        tiles = tile_image(img, tile_size=1200, overlap=0.4)
        # x starts: [0, 720, 800] (3); y starts: [0, 300] (2) -> 6 tiles
        self.assertEqual(len(tiles), 6)
        self.assertEqual([t.tile_id for t in tiles], list(range(6)))
        for t in tiles:
            self.assertEqual(t.image.size, (1200, 1200))


class TestCrossTileFilter(unittest.TestCase):
    def setUp(self):
        self.cfg = DetectConfig(
            cross_tile_min=2,
            high_score_thresh=0.8,
            merge_dist=100.0,
            final_thresh=0.6,
        )

    def test_keeps_multi_tile_support_and_weights_centroid(self):
        cands = [
            RawCandidate(cx=500.0, cy=500.0, x1=470.0, y1=470.0, x2=530.0, y2=530.0, score=0.75, tile_id=0),
            RawCandidate(cx=520.0, cy=510.0, x1=490.0, y1=480.0, x2=550.0, y2=540.0, score=0.50, tile_id=1),
        ]
        dets = cross_tile_filter(cands, self.cfg)
        self.assertEqual(len(dets), 1)
        det = dets[0]
        self.assertEqual(det.n_tiles, 2)
        self.assertAlmostEqual(det.score, 0.75)
        expected_cx = (500.0 * 0.75 + 520.0 * 0.50) / 1.25
        expected_cy = (500.0 * 0.75 + 510.0 * 0.50) / 1.25
        self.assertAlmostEqual(det.cx, expected_cx, places=5)
        self.assertAlmostEqual(det.cy, expected_cy, places=5)
        # Highest confidence box retained
        self.assertEqual((det.x1, det.y1, det.x2, det.y2), (470.0, 470.0, 530.0, 530.0))

    def test_discards_single_tile_low_score_even_near_border(self):
        # Border candidate (x=10, y=10) with n_tiles=1 and score=0.72 < 0.8 must be discarded (no border bypass).
        cands = [
            RawCandidate(cx=25.0, cy=25.0, x1=10.0, y1=10.0, x2=40.0, y2=40.0, score=0.72, tile_id=0),
            # Same-tile duplicate does not increase n_tiles
            RawCandidate(cx=30.0, cy=30.0, x1=15.0, y1=15.0, x2=45.0, y2=45.0, score=0.65, tile_id=0),
        ]
        dets = cross_tile_filter(cands, self.cfg)
        self.assertEqual(len(dets), 0)

    def test_keeps_single_tile_high_score(self):
        cands = [
            RawCandidate(cx=30.0, cy=30.0, x1=10.0, y1=10.0, x2=50.0, y2=50.0, score=0.85, tile_id=0),
        ]
        dets = cross_tile_filter(cands, self.cfg)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].n_tiles, 1)
        self.assertAlmostEqual(dets[0].score, 0.85)


class TestCountAnythingDetectorMocked(unittest.TestCase):
    def test_detect_image_with_mock_processor(self):
        cfg = DetectConfig(
            tile_size=1200,
            overlap=0.4,
            per_tile_thresh=0.3,
            final_thresh=0.6,
            cross_tile_min=2,
            high_score_thresh=0.8,
            merge_dist=100.0,
            device="cpu",
            sliding=True,
        )
        # Image size 1600x1200 -> 2 tiles: x=0 and x=400
        # Tile 0 returns box at [500, 500, 560, 560] score 0.70 -> cx=530, cy=530
        # Tile 1 returns box at [105, 505, 165, 565] (in global: cx=535, cy=535) score 0.65
        proc = _FakeProcessor([
            ([[500, 500, 560, 560]], [0.70]),
            ([[105, 505, 165, 565]], [0.65]),
        ])
        detector = CountAnythingDetector(cfg=cfg, processor=proc)

        with TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "frame_0001.jpg"
            Image.new("RGB", (1600, 1200), color=(50, 60, 70)).save(img_path)

            res = detector.detect_image(str(img_path), frame_idx=3)
            self.assertIsInstance(res, FrameDetections)
            self.assertEqual(res.frame_idx, 3)
            self.assertEqual(res.stem, "frame_0001")
            self.assertEqual((res.width, res.height), (1600, 1200))
            self.assertEqual(proc.calls, 2)
            self.assertEqual(len(res.detections), 1)
            self.assertEqual(res.detections[0].n_tiles, 2)
            self.assertAlmostEqual(res.detections[0].score, 0.70)


if __name__ == "__main__":
    unittest.main()
