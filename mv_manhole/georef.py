"""GNSS-assisted Sim(3) window trajectory alignment and sequence-level ENU asset georeferencing.

Implements Paper Section 3.3.5:
  - Per-window Umeyama Sim(3) alignment between Pi3 camera centers and GNSS ENU camera centers (Eq. 9).
  - Mapping window-local cluster centroids to the common ENU coordinate system (Eq. 10).
  - Sequence-level ENU coordinate fusion across contributing window clusters before WGS84 conversion (Eq. 11).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from mv_manhole.config import GeorefConfig
from mv_manhole.geo_utils import enu_to_gps, gps_to_enu
from mv_manhole.types import LocalCluster, MergedAsset, WindowGeometry


def umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Estimate closed-form least-squares 3D similarity transform (Umeyama 1991, Paper Eq. 9).

    Finds scale `s > 0`, proper rotation `R in SO(3)`, and translation `t in R^3`
    minimizing:
        sum_i || dst_i - (s * R @ src_i + t) ||_2^2

    Args:
        src: Source 3D points of shape (M, 3), e.g., Pi3 camera centers.
        dst: Target 3D points of shape (M, 3), e.g., GNSS ENU camera centers.

    Returns:
        Tuple `(s, R, t)` where `s` is float scale, `R` is (3, 3) float64 rotation matrix,
        and `t` is (3,) float64 translation vector.
    """
    src_arr = np.asarray(src, dtype=np.float64)
    dst_arr = np.asarray(dst, dtype=np.float64)
    if src_arr.ndim != 2 or src_arr.shape[1] != 3 or src_arr.shape != dst_arr.shape:
        raise ValueError(
            f"umeyama_sim3 expects matching (M, 3) arrays, got {src_arr.shape} and {dst_arr.shape}"
        )
    if src_arr.shape[0] < 3:
        raise ValueError(f"umeyama_sim3 requires at least M >= 3 points, got M={src_arr.shape[0]}")

    mu_src = src_arr.mean(axis=0)
    mu_dst = dst_arr.mean(axis=0)
    A = src_arr - mu_src
    B = dst_arr - mu_dst

    H = A.T @ B
    U, S, Vt = np.linalg.svd(H)
    d = float(np.sign(np.linalg.det(Vt.T @ U.T)))
    if d == 0.0:
        d = 1.0
    D = np.diag([1.0, 1.0, d])
    R = (Vt.T @ D @ U.T).astype(np.float64)

    var_src = float(np.sum(A ** 2))
    s = float(np.trace(np.diag(S) @ D) / var_src) if var_src > 1e-12 else 1.0
    t = (mu_dst - s * (R @ mu_src)).astype(np.float64)
    return s, R, t


def _extract_lla_from_record(rec: Any) -> Tuple[float, float, float, Optional[float]]:
    """Extract (lat, lon, abs_alt, rlt_alt) from a dict, GPSRecord, or tuple/list."""
    if isinstance(rec, Mapping):
        lat = float(rec["lat"] if "lat" in rec else rec["latitude"])
        lon = float(rec["lon"] if "lon" in rec else rec["longitude"])
        abs_alt = float(rec.get("abs_alt", rec.get("alt", rec.get("altitude", 0.0))))
        rlt_alt = float(rec["rlt_alt"]) if "rlt_alt" in rec and rec["rlt_alt"] is not None else None
        return lat, lon, abs_alt, rlt_alt
    if isinstance(rec, (tuple, list, np.ndarray)) and len(rec) >= 3:
        lat, lon, abs_alt = float(rec[0]), float(rec[1]), float(rec[2])
        rlt_alt = float(rec[3]) if len(rec) >= 4 and rec[3] is not None else None
        return lat, lon, abs_alt, rlt_alt
    raise TypeError(f"Unsupported GPS record format: {type(rec).__name__}")


def infer_reference_origin(
    gps_records: Mapping[str, Any],
) -> Tuple[float, float, float]:
    """Determine canonical ENU reference origin (ref_lat, ref_lon, ref_alt) from the first sorted stem."""
    if not gps_records:
        raise ValueError("Cannot infer reference origin from empty gps_records")
    first_stem = sorted(gps_records.keys())[0]
    lat, lon, abs_alt, _ = _extract_lla_from_record(gps_records[first_stem])
    return lat, lon, abs_alt


def align_window_trajectory(
    poses_c2w: Sequence[np.ndarray],
    stems: Sequence[str],
    gps_records: Mapping[str, Any],
    ref_lla: Optional[Tuple[float, float, float]] = None,
) -> Optional[Dict[str, Any]]:
    """Align a window's recovered Pi3 camera centers to GNSS ENU positions via Umeyama Sim(3).

    Implements Paper Eq. (9):
        c^enu_{m,i} = s_m * R_m @ c^{pi3}_{m,i} + t_m,   i = 1, ..., M

    Safely returns `None` if fewer than 3 frames in the window have valid GNSS records.
    """
    if not poses_c2w or not stems or not gps_records:
        return None

    if ref_lla is None:
        ref_lla = infer_reference_origin(gps_records)
    ref_lat, ref_lon, ref_alt = float(ref_lla[0]), float(ref_lla[1]), float(ref_lla[2])

    pi3_centers_list: List[np.ndarray] = []
    enu_centers_list: List[np.ndarray] = []
    abs_alts: List[float] = []
    rlt_alts: List[float] = []
    valid_stems: List[str] = []

    for pose, stem in zip(poses_c2w, stems):
        if stem not in gps_records:
            continue
        pose_arr = np.asarray(pose, dtype=np.float64)
        if pose_arr.shape not in ((4, 4), (3, 4)):
            continue
        c_pi3 = pose_arr[:3, 3]
        if not np.all(np.isfinite(c_pi3)):
            continue

        lat, lon, abs_alt, rlt_alt = _extract_lla_from_record(gps_records[stem])
        c_enu = gps_to_enu(lat, lon, abs_alt, ref_lat, ref_lon, ref_alt)

        pi3_centers_list.append(c_pi3)
        enu_centers_list.append(c_enu)
        abs_alts.append(abs_alt)
        if rlt_alt is not None and rlt_alt > 0:
            rlt_alts.append(rlt_alt)
        valid_stems.append(str(stem))

    M = len(pi3_centers_list)
    if M < 3:
        return None

    pi3_centers = np.stack(pi3_centers_list, axis=0).astype(np.float64)
    enu_centers = np.stack(enu_centers_list, axis=0).astype(np.float64)

    s, R, t = umeyama_sim3(pi3_centers, enu_centers)
    enu_aligned = s * (R @ pi3_centers.T).T + t
    residuals = np.linalg.norm(enu_centers - enu_aligned, axis=1)
    mean_err = float(np.mean(residuals))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    max_err = float(np.max(residuals))

    estimated_ground_z: Optional[float] = None
    if len(rlt_alts) == M:
        mean_cam_alt = float(np.mean(abs_alts))
        mean_flight_h = float(np.mean(rlt_alts))
        estimated_ground_z = (mean_cam_alt - mean_flight_h) - ref_alt

    return {
        "scale": s,
        "rotation": R,
        "translation": t,
        "residuals": residuals,
        "mean_error": mean_err,
        "rmse": rmse,
        "max_error": max_err,
        "valid_stems": valid_stems,
        "pi3_centers": pi3_centers,
        "enu_centers": enu_centers,
        "enu_aligned": enu_aligned,
        "estimated_ground_z": estimated_ground_z,
        "ref_lla": (ref_lat, ref_lon, ref_alt),
    }


def transform_point_sim3(
    point_world: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    ground_z: Optional[float] = None,
) -> np.ndarray:
    """Transform a window-world 3D coordinate to ENU via Sim(3) (Paper Eq. 10).

    Implements:
        X^enu_{m,k} = s_m * R_m @ X^world_{m,k} + t_m

    Optionally clamps the vertical (Up) coordinate `X^enu[2]` to `ground_z` when
    a ground-plane Z offset is explicitly configured.
    """
    pt = np.asarray(point_world, dtype=np.float64)
    R = np.asarray(rotation, dtype=np.float64)
    t = np.asarray(translation, dtype=np.float64)
    enu = (float(scale) * (R @ pt) + t).astype(np.float64)
    if ground_z is not None:
        enu = enu.copy()
        enu[2] = float(ground_z)
    return enu


def georeference_window_clusters(
    geom: WindowGeometry,
    clusters: Sequence[LocalCluster],
    gps_records: Mapping[str, Any],
    ref_lla: Optional[Tuple[float, float, float]] = None,
    cfg: Optional[GeorefConfig] = None,
    *,
    use_flight_height_ground_z: bool = False,
) -> Dict[int, np.ndarray]:
    """Align a 4-frame window to GNSS ENU and transform its local cluster centroids (Paper Eq. 9 & 10).

    Args:
        geom: WindowGeometry with Pi3 camera poses and stems for window m.
        clusters: Retained LocalClusters in window m.
        gps_records: Mapping from stem to GNSS record (lat, lon, abs_alt[, rlt_alt]).
        ref_lla: Reference ENU origin (ref_lat, ref_lon, ref_alt). Inferred if None.
        cfg: Optional GeorefConfig (supports explicit `ground_z_offset` clamping).
        use_flight_height_ground_z: If True and `cfg.ground_z_offset` is None, clamps
            ENU Up coordinate to `(mean_abs_alt - mean_rlt_alt) - ref_alt`.

    Returns:
        Dictionary mapping `local_cluster_id -> enu_coord` (shape (3,), float64).
        Returns `{}` if fewer than 3 frames in the window have GNSS records.
    """
    if not clusters or not gps_records:
        return {}

    alignment = align_window_trajectory(
        poses_c2w=geom.poses_c2w,
        stems=geom.stems,
        gps_records=gps_records,
        ref_lla=ref_lla,
    )
    if alignment is None:
        return {}

    s = alignment["scale"]
    R = alignment["rotation"]
    t = alignment["translation"]

    ground_z: Optional[float] = None
    if cfg is not None and cfg.ground_z_offset is not None:
        ground_z = float(cfg.ground_z_offset)
    elif use_flight_height_ground_z and alignment["estimated_ground_z"] is not None:
        ground_z = float(alignment["estimated_ground_z"])

    enu_by_cluster: Dict[int, np.ndarray] = {}
    for cluster in clusters:
        enu_pt = transform_point_sim3(
            point_world=cluster.centroid_world,
            scale=s,
            rotation=R,
            translation=t,
            ground_z=ground_z,
        )
        enu_by_cluster[int(cluster.local_cluster_id)] = enu_pt

    return enu_by_cluster


def fuse_asset_enu_and_georef(
    asset: MergedAsset,
    ref_lla: Tuple[float, float, float],
    enu_coords: Optional[Sequence[np.ndarray]] = None,
) -> MergedAsset:
    """Average an asset's aligned ENU coordinates across windows before converting to WGS84 (Paper Eq. 11).

    Implements:
        mean_X^enu_g = (1 / |C_g|) * sum_{(m,k) in C_g} X^enu_{m,k}
    followed by conversion of `mean_X^enu_g` to WGS84 (latitude, longitude, altitude).

    Args:
        asset: MergedAsset to georeference in-place.
        ref_lla: Reference ENU origin (ref_lat, ref_lon, ref_alt).
        enu_coords: Optional explicit sequence of ENU coordinates for the asset's window clusters.
            If None, uses `asset.enu_coords`.

    Returns:
        The updated MergedAsset with `mean_enu`, `latitude`, `longitude`, and `altitude` populated.
    """
    coords = list(enu_coords) if enu_coords is not None else list(asset.enu_coords)
    if coords:
        asset.enu_coords = [np.asarray(c, dtype=np.float64) for c in coords]
        stacked = np.stack(asset.enu_coords, axis=0)
        asset.mean_enu = np.mean(stacked, axis=0).astype(np.float64)

    if asset.mean_enu is not None:
        lat, lon, alt = enu_to_gps(
            float(asset.mean_enu[0]),
            float(asset.mean_enu[1]),
            float(asset.mean_enu[2]),
            float(ref_lla[0]),
            float(ref_lla[1]),
            float(ref_lla[2]),
        )
        asset.latitude = float(lat)
        asset.longitude = float(lon)
        asset.altitude = float(alt)

    return asset


def fuse_merged_assets_georef(
    assets: Sequence[MergedAsset],
    ref_lla: Tuple[float, float, float],
) -> List[MergedAsset]:
    """Apply sequence-level ENU averaging and WGS84 conversion (Paper Eq. 11) to a list of MergedAssets."""
    return [fuse_asset_enu_and_georef(asset, ref_lla) for asset in assets]
