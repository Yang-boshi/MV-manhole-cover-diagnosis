"""Geodesy and coordinate conversion utilities (WGS84 <-> ECEF <-> ENU) and GNSS loader.

Implements standard WGS84 ellipsoid transformations and local tangent plane (East-North-Up)
projections used for spatial anchoring in Section 3.3.5 of the paper.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np

# WGS84 ellipsoid constants
WGS84_A: float = 6378137.0
WGS84_F: float = 1.0 / 298.257223563
WGS84_B: float = WGS84_A * (1.0 - WGS84_F)
WGS84_E2: float = 2.0 * WGS84_F - WGS84_F ** 2
WGS84_EP2: float = (WGS84_A ** 2 - WGS84_B ** 2) / (WGS84_B ** 2)


class GPSRecord(dict):
    """Dictionary representing a single frame's GNSS record that also supports tuple-like indexing.

    Keys:
        'lat': Latitude in decimal degrees.
        'lon': Longitude in decimal degrees.
        'abs_alt': Absolute altitude in meters.
        'rlt_alt': Relative flight height above ground in meters.
        Optional IMU keys: 'pitch', 'roll', 'yaw'.

    Also supports integer indexing `rec[0] -> lat`, `rec[1] -> lon`, `rec[2] -> abs_alt`,
    `rec[3] -> rlt_alt` for seamless compatibility with tuple-based callers.
    """

    _INDEX_KEYS = ("lat", "lon", "abs_alt", "rlt_alt", "pitch", "roll", "yaw")

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            if 0 <= key < len(self._INDEX_KEYS):
                k = self._INDEX_KEYS[key]
                if k in self:
                    return super().__getitem__(k)
            raise IndexError(f"GPSRecord index out of range: {key}")
        return super().__getitem__(key)


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt: float) -> np.ndarray:
    """Convert WGS84 geodetic coordinates (latitude, longitude in degrees, altitude in m) to ECEF (X, Y, Z)."""
    lat = math.radians(float(lat_deg))
    lon = math.radians(float(lon_deg))
    alt_f = float(alt)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
    X = (N + alt_f) * cos_lat * math.cos(lon)
    Y = (N + alt_f) * cos_lat * math.sin(lon)
    Z = (N * (1.0 - WGS84_E2) + alt_f) * sin_lat
    return np.array([X, Y, Z], dtype=np.float64)


def ecef_to_geodetic(X: float, Y: float, Z: float) -> tuple[float, float, float]:
    """Convert ECEF (X, Y, Z) in meters back to WGS84 geodetic (lat_deg, lon_deg, alt)."""
    x_f, y_f, z_f = float(X), float(Y), float(Z)
    p = math.sqrt(x_f * x_f + y_f * y_f)
    if p < 1e-12:
        lat = math.copysign(math.pi / 2.0, z_f)
        lon = 0.0
        alt = abs(z_f) - WGS84_B
        return math.degrees(lat), math.degrees(lon), alt

    theta = math.atan2(z_f * WGS84_A, p * WGS84_B)
    lon = math.atan2(y_f, x_f)
    lat = math.atan2(
        z_f + WGS84_EP2 * WGS84_B * math.sin(theta) ** 3,
        p - WGS84_E2 * WGS84_A * math.cos(theta) ** 3,
    )
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat) ** 2)
    alt = p / math.cos(lat) - N
    return math.degrees(lat), math.degrees(lon), float(alt)


def _enu_rotation_matrix(ref_lat_deg: float, ref_lon_deg: float) -> np.ndarray:
    """Build 3x3 ECEF-to-ENU rotation matrix at reference geodetic latitude and longitude."""
    lat = math.radians(float(ref_lat_deg))
    lon = math.radians(float(ref_lon_deg))
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)
    return np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ],
        dtype=np.float64,
    )


def ecef_to_enu(
    ecef: np.ndarray,
    ref_ecef: np.ndarray,
    ref_lat_deg: float,
    ref_lon_deg: float,
) -> np.ndarray:
    """Transform ECEF coordinates into a local East-North-Up (ENU) frame anchored at ref_ecef."""
    dX = np.asarray(ecef, dtype=np.float64) - np.asarray(ref_ecef, dtype=np.float64)
    R = _enu_rotation_matrix(ref_lat_deg, ref_lon_deg)
    return R @ dX


def enu_to_ecef(
    e: float,
    n: float,
    u: float,
    ref_ecef: np.ndarray,
    ref_lat_deg: float,
    ref_lon_deg: float,
) -> np.ndarray:
    """Transform local East-North-Up (ENU) coordinates back to ECEF."""
    R = _enu_rotation_matrix(ref_lat_deg, ref_lon_deg)
    enu_vec = np.array([float(e), float(n), float(u)], dtype=np.float64)
    return np.asarray(ref_ecef, dtype=np.float64) + R.T @ enu_vec


def gps_to_enu(
    lat_deg: float,
    lon_deg: float,
    alt: float,
    ref_lat: float,
    ref_lon: float,
    ref_alt: float,
) -> np.ndarray:
    """Convert WGS84 (lat, lon, alt) directly into local ENU (East, North, Up) in meters."""
    ref_ecef = geodetic_to_ecef(ref_lat, ref_lon, ref_alt)
    ecef = geodetic_to_ecef(lat_deg, lon_deg, alt)
    return ecef_to_enu(ecef, ref_ecef, ref_lat, ref_lon)


def enu_to_gps(
    e: float,
    n: float,
    u: float,
    ref_lat: float,
    ref_lon: float,
    ref_alt: float,
) -> tuple[float, float, float]:
    """Convert local ENU (East, North, Up) coordinates in meters back to WGS84 (lat, lon, alt)."""
    ref_ecef = geodetic_to_ecef(ref_lat, ref_lon, ref_alt)
    ecef = enu_to_ecef(e, n, u, ref_ecef, ref_lat, ref_lon)
    return ecef_to_geodetic(float(ecef[0]), float(ecef[1]), float(ecef[2]))


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle horizontal distance in meters between two WGS84 lat/lon points."""
    radius = 6371000.0
    p1, p2 = math.radians(float(lat1)), math.radians(float(lat2))
    dp = math.radians(float(lat2) - float(lat1))
    dl = math.radians(float(lon2) - float(lon1))
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * radius * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a))))


def ground_intersection(cam_enu: np.ndarray, d_world: np.ndarray) -> np.ndarray | None:
    """Intersect a world ray originating at cam_enu with the z=0 plane."""
    cam = np.asarray(cam_enu, dtype=np.float64)
    ray = np.asarray(d_world, dtype=np.float64)
    if abs(ray[2]) < 1e-8:
        return None
    lam = -cam[2] / ray[2]
    if lam < 0:
        return None
    return cam + lam * ray


def load_gps_file(
    gps_path: str | Path,
    include_imu: bool = False,
) -> Dict[str, GPSRecord]:
    """Load synchronized UAV GNSS records from a CSV or TXT file.

    Supported formats (such as gps_fixed.txt / gps_float.txt):
      image_name,lat,lon,abs_alt,rlt_alt[,pitch,roll,yaw]
    Also supports whitespace-delimited lines and optional header/comment rows.

    Returns:
        Mapping from image stem (without extension) to a GPSRecord dictionary containing:
        'lat', 'lon', 'abs_alt', 'rlt_alt' (and 'pitch', 'roll', 'yaw' if include_imu=True),
        which also supports positional indexing (rec[0]=lat, rec[1]=lon, rec[2]=abs_alt).
    """
    path = Path(gps_path)
    if not path.exists():
        raise FileNotFoundError(f"GPS file not found: {path}")

    data: Dict[str, GPSRecord] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            if "," in line:
                row = [tok.strip() for tok in next(csv.reader([line]))]
            else:
                row = line.split()

            if len(row) < 3:
                continue

            try:
                lat = float(row[1])
                lon = float(row[2])
                abs_alt = float(row[3]) if len(row) > 3 and row[3] != "" else 0.0
                rlt_alt = float(row[4]) if len(row) > 4 and row[4] != "" else 0.0
            except ValueError:
                # Skip header lines such as "stem,lat,lon,abs_alt,rlt_alt"
                continue

            raw_name = os.path.basename(row[0].strip())
            stem = raw_name.rsplit(".", 1)[0] if "." in raw_name else raw_name

            entry = GPSRecord(
                lat=lat,
                lon=lon,
                abs_alt=abs_alt,
                rlt_alt=rlt_alt,
            )
            if include_imu and len(row) >= 8:
                try:
                    entry["pitch"] = float(row[5])
                    entry["roll"] = float(row[6])
                    entry["yaw"] = float(row[7])
                except ValueError:
                    pass
            data[stem] = entry

    return data
