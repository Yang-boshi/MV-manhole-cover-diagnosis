"""Configuration dataclasses and YAML serialization helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class DetectConfig:
    """Configuration for CountAnything sliding-window candidate extraction."""

    prompt: str = "manhole cover"
    tile_size: int = 1200
    overlap: float = 0.4
    per_tile_thresh: float = 0.3
    final_thresh: float = 0.6
    cross_tile_min: int = 2
    high_score_thresh: float = 0.8
    merge_dist: float = 100.0
    ckpt_path: str = ""
    count_anything_dir: str = ""
    device: str = "cuda"
    sliding: bool = True
    save_vis: bool = False


@dataclass
class Pi3Config:
    """Configuration for Pi3X feed-forward visual geometry inference."""

    max_size: int = 720
    ckpt_path: str = ""
    pi3_dir: str = ""
    device: str = "cuda"


@dataclass
class AssocConfig:
    """Configuration for within-window DBSCAN and cross-window asset merging."""

    eps: float = 0.04
    min_samples: int = 2
    min_views_keep: int = 2
    cross_window_px_thresh: float = 10.0
    roi_padding: int = 20
    roi_max_side: int = 0
    use_center_weight: bool = True
    fx: float = 6718.63
    fy: float = 6718.63
    cx: float = 3101.86
    cy: float = 2087.80


@dataclass
class GeorefConfig:
    """Configuration for GNSS-assisted Sim(3) spatial anchoring."""

    gps_path: str = ""
    ground_z_offset: Optional[float] = None


@dataclass
class DiagnosisConfig:
    """Configuration for multi-view asset-level condition diagnosis."""

    backbone: str = "dinov3"
    num_classes: int = 4
    app_dim: int = 256
    use_app_consistency: bool = True
    mode: str = "multi"
    pooling: str = "attention"
    checkpoint_path: str = ""
    dinov3_dir: str = ""
    device: str = "cuda"
    confidence_threshold: float = 0.0
    dropout: float = 0.2


@dataclass
class PipelineConfig:
    """Top-level configuration for the 4-stage streaming inspection pipeline."""

    input_dir: str = ""
    output_dir: str = ""
    window_size: int = 4
    stride: int = 2
    pipeline_depth: int = 2
    detect_queue_maxsize: int = 4
    pi3_queue_maxsize: int = 4
    diag_queue_maxsize: int = 8
    gpu_overlap: bool = False
    low_vram: str = "auto"  # "auto" | "true" | "false"
    low_vram_chunk_windows: int = 4
    prefetch_images: bool = True
    skip_done: bool = False
    save_intermediate: bool = True
    save_rois: bool = True
    save_annotated: bool = True
    cached_detections_dir: str = ""
    detect: DetectConfig = field(default_factory=DetectConfig)
    pi3: Pi3Config = field(default_factory=Pi3Config)
    assoc: AssocConfig = field(default_factory=AssocConfig)
    georef: GeorefConfig = field(default_factory=GeorefConfig)
    diagnosis: DiagnosisConfig = field(default_factory=DiagnosisConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration tree to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "PipelineConfig":
        """Build a PipelineConfig from a nested dictionary."""
        raw = dict(data or {})
        detect_cfg = _build_subconfig(DetectConfig, raw.pop("detect", None))
        pi3_cfg = _build_subconfig(Pi3Config, raw.pop("pi3", None))
        assoc_cfg = _build_subconfig(AssocConfig, raw.pop("assoc", None))
        georef_cfg = _build_subconfig(GeorefConfig, raw.pop("georef", None))
        diag_cfg = _build_subconfig(DiagnosisConfig, raw.pop("diagnosis", None))

        valid_top = {f for f in cls.__dataclass_fields__ if f not in {
            "detect", "pi3", "assoc", "georef", "diagnosis"
        }}
        filtered = {k: v for k, v in raw.items() if k in valid_top}
        return cls(
            **filtered,
            detect=detect_cfg,
            pi3=pi3_cfg,
            assoc=assoc_cfg,
            georef=georef_cfg,
            diagnosis=diag_cfg,
        )


def _build_subconfig(cls_type: type, data: Optional[Dict[str, Any]]) -> Any:
    if not data:
        return cls_type()
    valid = set(cls_type.__dataclass_fields__.keys())
    return cls_type(**{k: v for k, v in data.items() if k in valid})


def load_config(
    yaml_path: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> PipelineConfig:
    """Load PipelineConfig from a YAML file and apply optional nested overrides."""
    merged: Dict[str, Any] = {}
    if yaml_path is not None and str(yaml_path):
        path = Path(yaml_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config YAML not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config YAML must be a mapping, got {type(loaded).__name__}")
        merged = loaded

    if overrides:
        _deep_update(merged, overrides)
    return PipelineConfig.from_dict(merged)


def save_config(cfg: PipelineConfig, yaml_path: str | Path) -> None:
    """Serialize PipelineConfig to a YAML file."""
    path = Path(yaml_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, val in updates.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], val)
        elif val is not None:
            base[key] = val
    return base
