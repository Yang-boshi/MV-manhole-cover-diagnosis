"""Unit tests for annotated frame and per-asset ROI sheet rendering."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mv_manhole.types import AssetDiagnosisRecord, MergedAsset, ObservationRecord
from mv_manhole.visualize import (
    asset_color_bgr,
    format_asset_label_lines,
    render_annotated_images,
    save_asset_observations_index,
)


class TestVisualize(unittest.TestCase):
    def test_distinct_and_deterministic_asset_colors(self):
        colors = [asset_color_bgr(i) for i in range(25)]
        self.assertEqual(asset_color_bgr(0), asset_color_bgr(0))
        self.assertEqual(len(set(colors[:20])), 20)
        self.assertNotEqual(colors[0], colors[1])

    def test_format_label_lines_with_and_without_gps(self):
        rec_gps = AssetDiagnosisRecord(
            asset_id=3,
            condition_id=1,
            condition_label="damaged",
            confidence=0.912,
            probabilities={"damaged": 0.912},
            num_views=4,
            latitude=31.915123,
            longitude=118.781145,
        )
        lines = format_asset_label_lines(rec_gps)
        self.assertEqual(lines[0], "ID:3 | damaged (0.91)")
        self.assertEqual(lines[1], "(31.915123, 118.781145)")

        rec_nogps = AssetDiagnosisRecord(
            asset_id=2,
            condition_id=-1,
            condition_label="uncertain",
            confidence=0.45,
            probabilities={},
            num_views=2,
        )
        lines_nogps = format_asset_label_lines(rec_nogps)
        self.assertEqual(lines_nogps[0], "ID:2 | uncertain")
        self.assertEqual(lines_nogps[1], "GPS: N/A")

    def test_render_annotated_images_and_asset_sheets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            out_dir = root / "output"
            roi_dir0 = out_dir / "assets" / "asset_0000"
            roi_dir1 = out_dir / "assets" / "asset_0001"
            img_dir.mkdir(parents=True)
            roi_dir0.mkdir(parents=True)
            roi_dir1.mkdir(parents=True)

            p0 = img_dir / "frame_0000.jpg"
            p1 = img_dir / "frame_0001.jpg"
            blank = np.full((480, 640, 3), 120, dtype=np.uint8)
            cv2.imwrite(str(p0), blank)
            cv2.imwrite(str(p1), blank)

            roi_img = np.full((120, 120, 3), 80, dtype=np.uint8)
            r0_f0 = roi_dir0 / "frame_0000.jpg"
            r0_f1 = roi_dir0 / "frame_0001.jpg"
            r1_f0 = roi_dir1 / "frame_0000.jpg"
            for rp in (r0_f0, r0_f1, r1_f0):
                cv2.imwrite(str(rp), roi_img)

            assets = [
                MergedAsset(
                    asset_id=0,
                    latitude=31.915100,
                    longitude=118.781100,
                    observations=[
                        ObservationRecord(0, 0, "frame_0000", str(p0), 120.0, 140.0, (90.0, 110.0, 150.0, 170.0), 0.95, 0.9),
                        ObservationRecord(1, 1, "frame_0001", str(p1), 130.0, 145.0, (100.0, 115.0, 160.0, 175.0), 0.92, 0.9),
                    ],
                ),
                MergedAsset(
                    asset_id=1,
                    latitude=31.915200,
                    longitude=118.781200,
                    observations=[
                        ObservationRecord(2, 0, "frame_0000", str(p0), 400.0, 300.0, (370.0, 270.0, 430.0, 330.0), 0.89, 0.8),
                    ],
                ),
            ]
            records = [
                AssetDiagnosisRecord(
                    asset_id=0,
                    condition_id=0,
                    condition_label="intact",
                    confidence=0.96,
                    probabilities={"intact": 0.96},
                    num_views=2,
                    frames=["frame_0000", "frame_0001"],
                    latitude=31.915100,
                    longitude=118.781100,
                    roi_paths=[str(r0_f0), str(r0_f1)],
                ),
                AssetDiagnosisRecord(
                    asset_id=1,
                    condition_id=2,
                    condition_label="displaced",
                    confidence=0.88,
                    probabilities={"displaced": 0.88},
                    num_views=1,
                    frames=["frame_0000"],
                    latitude=31.915200,
                    longitude=118.781200,
                    roi_paths=[str(r1_f0)],
                ),
            ]

            obs_json = save_asset_observations_index(assets, out_dir)
            self.assertTrue(Path(obs_json).is_file())

            rendered = render_annotated_images(
                assets=assets,
                records=records,
                output_dir=out_dir,
                image_paths=[p0, p1],
                save_asset_sheets=True,
            )
            self.assertEqual(len(rendered["annotated_images"]), 2)
            self.assertEqual(len(rendered["annotated_assets"]), 2)

            img0_out = cv2.imread(str(out_dir / "annotated_images" / "frame_0000.jpg"))
            img1_out = cv2.imread(str(out_dir / "annotated_images" / "frame_0001.jpg"))
            self.assertIsNotNone(img0_out)
            self.assertEqual(img0_out.shape, (480, 640, 3))
            # Both boxes + labels visibly modified the frames.
            self.assertFalse(np.array_equal(img0_out, blank))
            self.assertFalse(np.array_equal(img1_out, blank))
            # Check asset 0 and asset 1 drew distinct colors matching their palette entries (within JPEG tolerance).
            c0 = np.array(img0_out[110, 90], dtype=np.int32)
            c1 = np.array(img0_out[270, 370], dtype=np.int32)
            p0_col = np.array(asset_color_bgr(0), dtype=np.int32)
            p1_col = np.array(asset_color_bgr(1), dtype=np.int32)
            self.assertLess(np.linalg.norm(c0 - p0_col), 40.0)
            self.assertLess(np.linalg.norm(c1 - p1_col), 40.0)
            self.assertGreater(np.linalg.norm(c0 - c1), 80.0)
            self.assertTrue((out_dir / "annotated_assets" / "asset_0000.jpg").is_file())
            self.assertTrue((out_dir / "annotated_assets" / "asset_0001.jpg").is_file())


if __name__ == "__main__":
    unittest.main()
