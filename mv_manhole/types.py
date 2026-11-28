"""Core shared data structures for the multi-view manhole cover inspection pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CONDITION_LABELS: Tuple[str, ...] = ("intact", "damaged", "displaced", "missing")


@dataclass
class Detection:
    """Single 2D manhole cover candidate detection in source-image pixel coordinates."""

    cx: float
    cy: float
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    n_tiles: int = 1

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        """Return bounding box as (x1, y1, x2, y2)."""
        return (self.x1, self.y1, self.x2, self.y2)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize detection to a JSON-friendly dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Detection":
        """Reconstruct a Detection from a dictionary."""
        return cls(
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            x1=float(data["x1"]),
            y1=float(data["y1"]),
            x2=float(data["x2"]),
            y2=float(data["y2"]),
            score=float(data["score"]),
            n_tiles=int(data.get("n_tiles", 1)),
        )


@dataclass
class FrameDetections:
    """All retained candidate detections for a single source UAV frame."""

    frame_idx: int
    stem: str
    image_path: str
    width: int
    height: int
    detections: List[Detection] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize frame detections to a JSON-friendly dictionary."""
        return {
            "frame_idx": self.frame_idx,
            "stem": self.stem,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
            "detections": [d.to_dict() for d in self.detections],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameDetections":
        """Reconstruct FrameDetections from a dictionary."""
        return cls(
            frame_idx=int(data["frame_idx"]),
            stem=str(data["stem"]),
            image_path=str(data["image_path"]),
            width=int(data["width"]),
            height=int(data["height"]),
            detections=[Detection.from_dict(d) for d in data.get("detections", [])],
        )


@dataclass
class WindowGeometry:
    """Local 3D poses and point maps produced by Pi3 for a 4-frame window."""

    window_idx: int
    frame_indices: List[int]
    stems: List[str]
    poses_c2w: List[np.ndarray]
    point_maps: List[np.ndarray]


@dataclass
class ObservationRecord:
    """Single detection projected into a window's local 3D world frame."""

    obs_id: int
    frame_idx: int
    stem: str
    image_path: str
    u: float
    v: float
    bbox: Tuple[float, float, float, float]
    score: float
    center_weight: float
    point_world: Optional[np.ndarray] = None


@dataclass
class LocalCluster:
    """Within-window DBSCAN asset cluster supported by multiple source frames."""

    window_idx: int
    local_cluster_id: int
    centroid_world: np.ndarray
    observations: List[ObservationRecord] = field(default_factory=list)


@dataclass
class MergedAsset:
    """Sequence-level physical manhole cover asset consolidated across windows."""

    asset_id: int
    observations: List[ObservationRecord] = field(default_factory=list)
    window_clusters: List[Tuple[int, int]] = field(default_factory=list)
    enu_coords: List[np.ndarray] = field(default_factory=list)
    mean_enu: Optional[np.ndarray] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude: Optional[float] = None


@dataclass
class AssetDiagnosisRecord:
    """Final asset-level condition record with optional ENU/WGS84 georeference."""

    asset_id: int
    condition_id: int
    condition_label: str
    confidence: float
    probabilities: Dict[str, float]
    num_views: int
    frames: List[str] = field(default_factory=list)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude: Optional[float] = None
    enu_E: Optional[float] = None
    enu_N: Optional[float] = None
    enu_U: Optional[float] = None
    roi_paths: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to a flat JSON-serializable dictionary."""
        return {
            "asset_id": self.asset_id,
            "condition_id": self.condition_id,
            "condition_label": self.condition_label,
            "confidence": self.confidence,
            "probabilities": dict(self.probabilities),
            "num_views": self.num_views,
            "frames": list(self.frames),
            "latitude": self.latitude,
            "longitude": self.longitude,
            "altitude": self.altitude,
            "enu_E": self.enu_E,
            "enu_N": self.enu_N,
            "enu_U": self.enu_U,
            "roi_paths": list(self.roi_paths),
        }
