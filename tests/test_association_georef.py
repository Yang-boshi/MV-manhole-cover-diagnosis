"""Unit tests for geometry, geo_utils, association, and georef."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mv_manhole.association import (
    CrossWindowMerger,
    associate_window,
    compute_center_weight,
    deduplicate_observations,
    extract_roi_bbox,
    match_shared_frame_observations,
)
from mv_manhole.config import AssocConfig, GeorefConfig
from mv_manhole.geo_utils import (
    ecef_to_enu,
    ecef_to_geodetic,
    enu_to_ecef,
    enu_to_gps,
    geodetic_to_ecef,
    gps_to_enu,
    haversine_distance,
    load_gps_file,
)
from mv_manhole.geometry import (
    install_svd_cpu_fallback,
    is_valid_point_3d,
    local_to_world,
    sample_point_map,
)
from mv_manhole.georef import (
    align_window_trajectory,
    fuse_asset_enu_and_georef,
    georeference_window_clusters,
    umeyama_sim3,
)
from mv_manhole.types import (
    Detection,
    FrameDetections,
    LocalCluster,
    MergedAsset,
    ObservationRecord,
    WindowGeometry,
)


class TestGeoUtils(unittest.TestCase):
    def test_wgs84_ecef_enu_roundtrip(self):
        ref_lat, ref_lon, ref_alt = 32.0584, 118.7965, 25.0
        target_lat, target_lon, target_alt = 32.0592, 118.7975, 27.5

        ecef = geodetic_to_ecef(target_lat, target_lon, target_alt)
        lat2, lon2, alt2 = ecef_to_geodetic(*ecef)
        self.assertAlmostEqual(lat2, target_lat, places=7)
        self.assertAlmostEqual(lon2, target_lon, places=7)
        self.assertAlmostEqual(alt2, target_alt, places=4)

        enu = gps_to_enu(target_lat, target_lon, target_alt, ref_lat, ref_lon, ref_alt)
        self.assertGreater(enu[0], 0.0)
        self.assertGreater(enu[1], 0.0)
        lat3, lon3, alt3 = enu_to_gps(enu[0], enu[1], enu[2], ref_lat, ref_lon, ref_alt)
        self.assertAlmostEqual(lat3, target_lat, places=7)
        self.assertAlmostEqual(lon3, target_lon, places=7)
        self.assertAlmostEqual(alt3, target_alt, places=4)

        ref_ecef = geodetic_to_ecef(ref_lat, ref_lon, ref_alt)
        back_ecef = enu_to_ecef(enu[0], enu[1], enu[2], ref_ecef, ref_lat, ref_lon)
        self.assertTrue(np.allclose(back_ecef, ecef, atol=1e-4))
        enu2 = ecef_to_enu(back_ecef, ref_ecef, ref_lat, ref_lon)
        self.assertTrue(np.allclose(enu2, enu, atol=1e-6))

    def test_haversine_distance(self):
        d = haversine_distance(32.0, 118.0, 32.001, 118.0)
        self.assertAlmostEqual(d, 111.19, delta=1.0)

    def test_load_gps_file_csv_with_header(self):
        with TemporaryDirectory() as tmp:
            gps_path = Path(tmp) / "gps_fixed.txt"
            gps_path.write_text(
                "# comment\n"
                "image_name,lat,lon,abs_alt,rlt_alt,pitch,roll,yaw\n"
                "DJI_0001.JPG,32.0584,118.7965,75.2,50.1,-89.5,0.1,12.3\n"
                "DJI_0002.JPG,32.0585,118.7966,75.3,50.2,-89.6,0.2,12.4\n",
                encoding="utf-8",
            )
            records = load_gps_file(gps_path, include_imu=True)
            self.assertEqual(set(records.keys()), {"DJI_0001", "DJI_0002"})
            self.assertAlmostEqual(records["DJI_0001"]["lat"], 32.0584)
            self.assertAlmostEqual(records["DJI_0002"]["rlt_alt"], 50.2)
            self.assertAlmostEqual(records["DJI_0001"]["yaw"], 12.3)


class TestGeometry(unittest.TestCase):
    def test_install_svd_fallback_idempotent(self):
        install_svd_cpu_fallback()
        install_svd_cpu_fallback()

    def test_sample_point_map_and_fallback(self):
        ptmap = np.zeros((10, 20, 3), dtype=np.float32)
        ptmap[:, :, 2] = 5.0
        for y in range(10):
            for x in range(20):
                ptmap[y, x, 0] = float(x)
                ptmap[y, x, 1] = float(y)
        ptmap[5, 10] = np.array([np.nan, np.nan, np.nan], dtype=np.float32)

        pt = sample_point_map(ptmap, u_orig=3072.0, v_orig=2048.0, H_orig=4096, W_orig=6144)
        self.assertTrue(is_valid_point_3d(pt))
        self.assertAlmostEqual(pt[2], 5.0)

        pt2 = sample_point_map(ptmap, u_orig=614.4, v_orig=819.2, H_orig=4096, W_orig=6144)
        self.assertTrue(np.allclose(pt2, [2.0, 2.0, 5.0]))

    def test_local_to_world_single_and_batch(self):
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        pose[:3, 3] = np.array([10.0, 20.0, 30.0])

        p = local_to_world(np.array([1.0, 2.0, 3.0]), pose)
        self.assertTrue(np.allclose(p, [8.0, 21.0, 33.0]))

        pts = local_to_world(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]), pose)
        self.assertTrue(np.allclose(pts, [[8.0, 21.0, 33.0], [10.0, 20.0, 30.0]]))


class TestAssociationAndCrossWindowMerge(unittest.TestCase):
    def test_center_weight_and_fallback(self):
        w_center = compute_center_weight(3101.86, 2087.80, cx=3101.86, cy=2087.80, width=6144, height=4096)
        w_edge = compute_center_weight(100.0, 100.0, cx=3101.86, cy=2087.80, width=6144, height=4096)
        self.assertAlmostEqual(w_center, 1.0)
        self.assertLess(w_edge, 1.0)

        # Synthetic 640x480 image falls back to (320, 240) if cx/cy exceed bounds
        w_syn = compute_center_weight(320.0, 240.0, cx=3101.86, cy=2087.80, width=640, height=480)
        self.assertAlmostEqual(w_syn, 1.0)

    def test_associate_window_filters_single_frame_noise(self):
        cfg = AssocConfig(eps=0.05, min_samples=2, min_views_keep=2)
        # 4 frames with constant point maps; manhole A at (1.0, 2.0, 5.0) in frames 0,1;
        # isolated noise B in frame 0 only at (9.0, 9.0, 5.0).
        ptmap = np.zeros((10, 10, 3), dtype=np.float32)
        ptmap[2, 2] = [1.0, 2.0, 5.0]
        ptmap[8, 8] = [9.0, 9.0, 5.0]

        poses = [np.eye(4, dtype=np.float64) for _ in range(4)]
        ptmaps = [ptmap.copy() for _ in range(4)]
        geom = WindowGeometry(window_idx=0, frame_indices=[0, 1, 2, 3], stems=["f0", "f1", "f2", "f3"],
                              poses_c2w=poses, point_maps=ptmaps)

        dets = [
            FrameDetections(0, "f0", "f0.jpg", 100, 100, [
                Detection(cx=20.0, cy=20.0, x1=10.0, y1=10.0, x2=30.0, y2=30.0, score=0.9),
                Detection(cx=80.0, cy=80.0, x1=70.0, y1=70.0, x2=90.0, y2=90.0, score=0.9),
            ]),
            FrameDetections(1, "f1", "f1.jpg", 100, 100, [
                Detection(cx=20.0, cy=20.0, x1=10.0, y1=10.0, x2=30.0, y2=30.0, score=0.85),
            ]),
            FrameDetections(2, "f2", "f2.jpg", 100, 100, []),
            FrameDetections(3, "f3", "f3.jpg", 100, 100, []),
        ]
        clusters = associate_window(dets, geom, cfg)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(len(clusters[0].observations), 2)
        self.assertTrue(np.allclose(clusters[0].centroid_world, [1.0, 2.0, 5.0], atol=1e-4))

    def test_cross_window_merge_dedup_and_streaming_eviction(self):
        # Window 0: frames [0,1,2,3] -> Asset A (frames 0,1) and Asset B (frames 2,3)
        # Window 1: frames [2,3,4,5] -> Asset B (frames 2,3,4,5) linked via shared frames 2,3
        # Window 2: frames [4,5,6,7] -> empty
        def _obs(fid, u, v, score=0.9):
            return ObservationRecord(
                obs_id=0, frame_idx=fid, stem=f"f{fid}", image_path=f"f{fid}.jpg",
                u=u, v=v, bbox=(u - 10, v - 10, u + 10, v + 10),
                score=score, center_weight=1.0, point_world=np.zeros(3),
            )

        w0_clusters = [
            LocalCluster(0, 0, np.array([1.0, 0.0, 0.0]), [_obs(0, 100, 100), _obs(1, 105, 100)]),
            LocalCluster(0, 1, np.array([2.0, 0.0, 0.0]), [_obs(2, 300, 200, 0.8), _obs(3, 305, 200, 0.85)]),
        ]
        w1_clusters = [
            LocalCluster(1, 0, np.array([2.0, 0.0, 0.0]), [
                _obs(2, 303, 202, 0.95),  # matches w0 cluster 1 within 10 px, higher score
                _obs(3, 306, 201, 0.80),
                _obs(4, 310, 205, 0.90),
                _obs(5, 312, 206, 0.88),
            ]),
        ]

        merger = CrossWindowMerger(AssocConfig(cross_window_px_thresh=10.0, min_views_keep=2))
        ready0 = merger.advance_window(
            0, w0_clusters, enu_by_cluster={0: np.array([1.0, 1.0, 0.0]), 1: np.array([2.0, 2.0, 0.0])},
            next_window_start=2,
        )
        # Asset A only has frames 0,1 (< next_window_start=2) -> evicted immediately!
        self.assertEqual(len(ready0), 1)
        self.assertEqual([o.frame_idx for o in ready0[0].observations], [0, 1])

        ready1 = merger.advance_window(
            1, w1_clusters, enu_by_cluster={0: np.array([2.2, 2.2, 0.0])},
            next_window_start=4,
        )
        # Asset B extends to frame 5 >= 4, so not evicted yet
        self.assertEqual(len(ready1), 0)

        rem = merger.flush_all()
        self.assertEqual(len(rem), 1)
        merged_b = rem[0]
        # Shared frames 2 & 3 MUST be de-duplicated -> [2, 3, 4, 5] (4 views, not 6!)
        self.assertEqual([o.frame_idx for o in merged_b.observations], [2, 3, 4, 5])
        # Frame 2 keeps higher score 0.95
        self.assertAlmostEqual(merged_b.observations[0].score, 0.95)
        # ENU averaged across both windows: ([2.0,2.0,0] + [2.2,2.2,0])/2 = [2.1,2.1,0]
        self.assertTrue(np.allclose(merged_b.mean_enu, [2.1, 2.1, 0.0]))

    def test_1to1_matching_and_roi_crop_clamping(self):
        left = [ObservationRecord(0, 2, "f2", "f2.jpg", 100.0, 100.0, (90, 90, 110, 110), 0.9, 1.0, np.zeros(3))]
        right = [
            ObservationRecord(0, 2, "f2", "f2.jpg", 104.0, 100.0, (94, 90, 114, 110), 0.8, 1.0, np.zeros(3)),
            ObservationRecord(1, 2, "f2", "f2.jpg", 101.0, 100.0, (91, 90, 111, 110), 0.9, 1.0, np.zeros(3)),
        ]
        matches = match_shared_frame_observations(left, right, px_thresh=10.0)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0][:2], (0, 1))  # closest (1 px) matched 1-to-1

        img = np.zeros((100, 100, 3), dtype=np.uint8)
        crop = extract_roi_bbox(img, (0.0, 0.0, 20.0, 20.0), padding=20, max_side=50)
        self.assertIsNotNone(crop)
        self.assertEqual(crop.shape, (50, 50, 3))

        # Deduplication helper sanity check
        dedup = deduplicate_observations(left + right)
        self.assertEqual(len(dedup), 1)


class TestGeoref(unittest.TestCase):
    def test_umeyama_sim3_and_sequence_fusion(self):
        src = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float64)
        theta = np.deg2rad(35.0)
        R_true = np.array([
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        s_true = 12.5
        t_true = np.array([30.0, -15.0, 50.0], dtype=np.float64)
        dst = s_true * (R_true @ src.T).T + t_true

        s, R, t = umeyama_sim3(src, dst)
        self.assertAlmostEqual(s, s_true, places=5)
        self.assertTrue(np.allclose(R, R_true, atol=1e-5))
        self.assertTrue(np.allclose(t, t_true, atol=1e-5))

        # Build WindowGeometry + synthetic GNSS records at dst ENU locations
        ref_lla = (32.0584, 118.7965, 25.0)
        gps_records = {}
        poses = []
        stems = [f"f{i}" for i in range(4)]
        for i, st in enumerate(stems):
            pose = np.eye(4, dtype=np.float64)
            pose[:3, 3] = src[i]
            poses.append(pose)
            lat, lon, alt = enu_to_gps(dst[i, 0], dst[i, 1], dst[i, 2], *ref_lla)
            gps_records[st] = {"lat": lat, "lon": lon, "abs_alt": alt, "rlt_alt": 50.0}

        geom = WindowGeometry(0, [0, 1, 2, 3], stems, poses, [np.zeros((4, 4, 3))] * 4)
        align = align_window_trajectory(poses, stems, gps_records, ref_lla=ref_lla)
        self.assertIsNotNone(align)
        self.assertLess(align["rmse"], 1e-4)

        cluster = LocalCluster(0, 0, np.array([0.5, 0.5, -4.0]), [])
        enu_map = georeference_window_clusters(geom, [cluster], gps_records, ref_lla=ref_lla, cfg=GeorefConfig())
        expected_enu = s_true * (R_true @ cluster.centroid_world) + t_true
        self.assertTrue(np.allclose(enu_map[0], expected_enu, atol=1e-4))

        asset = MergedAsset(
            asset_id=0,
            enu_coords=[expected_enu, expected_enu + np.array([2.0, 0.0, 0.0])],
        )
        fuse_asset_enu_and_georef(asset, ref_lla)
        self.assertTrue(np.allclose(asset.mean_enu, expected_enu + np.array([1.0, 0.0, 0.0]), atol=1e-4))
        self.assertIsNotNone(asset.latitude)
        self.assertIsNotNone(asset.longitude)


if __name__ == "__main__":
    unittest.main()
