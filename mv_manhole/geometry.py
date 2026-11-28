"""Feed-forward visual geometry (Pi3X) inference and 2D-to-3D point projection.

Implements Paper Section 3.3.1 (Feed-forward visual geometry) and Section 3.3.2
(Mapping detections to three-dimensional points, Equations 2 and 3).
"""

from __future__ import annotations

import gc
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from mv_manhole.config import Pi3Config
from mv_manhole.types import WindowGeometry

_SVD_FALLBACK_INSTALLED: bool = False


def install_svd_cpu_fallback() -> None:
    """Install a CPU fallback wrapper around torch.svd.

    CountAnything (SAM3) can pollute the CUDA cuSOLVER state so subsequent
    `torch.svd` calls inside Pi3X fail on GPU tensors. Wrapping `torch.svd`
    to run on CPU and return tensors on the original device prevents this crash.
    Idempotent: safe to call multiple times.
    """
    global _SVD_FALLBACK_INSTALLED
    if _SVD_FALLBACK_INSTALLED:
        return

    try:
        import torch
    except ImportError:
        return

    if getattr(torch.svd, "_is_cpu_fallback", False):
        _SVD_FALLBACK_INSTALLED = True
        return

    _svd_orig = torch.svd

    def _svd_cpu_fallback(
        mat: Any,
        some: bool = True,
        compute_uv: bool = True,
        *,
        out: Any = None,
    ) -> Any:
        u, s, v = _svd_orig(mat.detach().cpu() if mat.is_cuda else mat, some=some, compute_uv=compute_uv)
        if mat.is_cuda:
            u = u.to(mat.device)
            s = s.to(mat.device)
            v = v.to(mat.device)
        if out is not None and isinstance(out, tuple) and len(out) == 3:
            out[0].copy_(u)
            out[1].copy_(s)
            out[2].copy_(v)
            return out
        return u, s, v

    setattr(_svd_cpu_fallback, "_is_cpu_fallback", True)
    torch.svd = _svd_cpu_fallback
    _SVD_FALLBACK_INSTALLED = True


# Backward-compatible alias used in legacy scripts
install_svd_fix = install_svd_cpu_fallback


def is_valid_point_3d(pt: np.ndarray, eps: float = 1e-12) -> bool:
    """Check whether a 3D point is finite and non-zero."""
    arr = np.asarray(pt, dtype=np.float64)
    if arr.shape != (3,):
        return False
    if not np.all(np.isfinite(arr)):
        return False
    if float(np.linalg.norm(arr)) <= eps:
        return False
    return True


def sample_point_map(
    ptmap: np.ndarray,
    u_orig: float,
    v_orig: float,
    H_orig: int,
    W_orig: int,
    *,
    allow_fallback: bool = True,
    search_radius: int = 3,
) -> np.ndarray:
    """Sample a 3D local coordinate from a Pi3 point map (Paper Eq. 2).

    Maps source-image pixel centroid (u_orig, v_orig) from resolution (W_orig, H_orig)
    to point-map grid resolution (w_t, h_t):
        X_local = P_t(round(u_k * w_t / W), round(v_k * h_t / H))

    Includes bounds clipping and validity checking (finite and non-zero). If the
    sampled point is non-finite or all-zero, issues a warning and optionally searches
    a small neighborhood around (vi, ui) for the nearest valid 3D point.

    Args:
        ptmap: Array of shape (h_t, w_t, 3) containing per-pixel local 3D coordinates.
        u_orig: Horizontal pixel coordinate in the original image.
        v_orig: Vertical pixel coordinate in the original image.
        H_orig: Original image height H in pixels.
        W_orig: Original image width W in pixels.
        allow_fallback: Whether to search local neighborhood if the exact pixel is invalid.
        search_radius: Max Chebyshev radius in point-map pixels for fallback search.

    Returns:
        1D numpy array of shape (3,) with dtype float64.
    """
    arr = np.asarray(ptmap)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected point map of shape (H, W, 3), got {arr.shape}")
    if H_orig <= 0 or W_orig <= 0:
        raise ValueError(f"H_orig and W_orig must be positive, got H_orig={H_orig}, W_orig={W_orig}")

    h_pi3, w_pi3 = arr.shape[:2]
    u_pi3 = float(u_orig) * (w_pi3 / float(W_orig))
    v_pi3 = float(v_orig) * (h_pi3 / float(H_orig))

    ui = int(round(float(np.clip(u_pi3, 0, w_pi3 - 1))))
    vi = int(round(float(np.clip(v_pi3, 0, h_pi3 - 1))))

    pt = arr[vi, ui].astype(np.float64)
    if is_valid_point_3d(pt):
        return pt

    warnings.warn(
        f"Invalid point map sample at (u={u_orig:.1f}, v={v_orig:.1f}) -> "
        f"grid (ui={ui}, vi={vi}): {pt}. Attempting neighborhood fallback.",
        RuntimeWarning,
        stacklevel=2,
    )

    if allow_fallback and search_radius > 0:
        for r in range(1, search_radius + 1):
            y0 = max(0, vi - r)
            y1 = min(h_pi3, vi + r + 1)
            x0 = max(0, ui - r)
            x1 = min(w_pi3, ui + r + 1)
            patch = arr[y0:y1, x0:x1].astype(np.float64)
            finite_mask = np.all(np.isfinite(patch), axis=-1)
            nonzero_mask = np.linalg.norm(patch, axis=-1) > 1e-12
            valid_mask = finite_mask & nonzero_mask
            if np.any(valid_mask):
                ys, xs = np.where(valid_mask)
                dy = (ys + y0) - vi
                dx = (xs + x0) - ui
                dists = dy * dy + dx * dx
                best_idx = int(np.argmin(dists))
                return patch[ys[best_idx], xs[best_idx]].astype(np.float64)

    if not np.all(np.isfinite(pt)):
        return np.zeros(3, dtype=np.float64)
    return pt


def local_to_world(pt_local: np.ndarray, pose_c2w: np.ndarray) -> np.ndarray:
    """Transform 3D local camera point(s) into the window's shared world coordinate frame (Paper Eq. 3).

    Implements:
        [X_world; 1] = T_t [X_local; 1]  =>  X_world = R_t @ X_local + t_t

    Args:
        pt_local: Array of shape (3,) for a single point or (N, 3) for multiple points.
        pose_c2w: Camera-to-world transformation matrix of shape (4, 4) or (3, 4).

    Returns:
        Transformed point(s) in window world coordinates with shape (3,) or (N, 3), dtype float64.
    """
    pt = np.asarray(pt_local, dtype=np.float64)
    pose = np.asarray(pose_c2w, dtype=np.float64)
    if pose.shape not in ((4, 4), (3, 4)):
        raise ValueError(f"Expected pose_c2w of shape (4, 4) or (3, 4), got {pose.shape}")

    R = pose[:3, :3]
    t = pose[:3, 3]

    if pt.ndim == 1:
        if pt.shape != (3,):
            raise ValueError(f"Expected 1D point of shape (3,), got {pt.shape}")
        return (R @ pt + t).astype(np.float64)
    if pt.ndim == 2 and pt.shape[1] == 3:
        return ((R @ pt.T).T + t).astype(np.float64)
    raise ValueError(f"Expected pt_local of shape (3,) or (N, 3), got {pt.shape}")


def _resolve_pi3_paths(cfg: Pi3Config) -> Tuple[str, str]:
    """Resolve Pi3 repository path and model checkpoint path.

    Search order for Pi3 repo:
      cfg.pi3_dir -> $PI3_DIR -> <repo>/third_party/Pi3 -> <repo>/Pi3 -> <repo>/../Pi3
    Search order for checkpoint:
      cfg.ckpt_path -> $PI3_CKPT -> <repo>/weights/pi3/model.safetensors ->
      <repo>/weight/pi3/model.safetensors -> <repo>/../weight/pi3/model.safetensors
    """
    repo_dir = Path(__file__).resolve().parents[1]
    workspace_root = repo_dir.parent

    pi3_candidates = [
        Path(p).expanduser()
        for p in (cfg.pi3_dir, os.environ.get("PI3_DIR", ""))
        if p
    ] + [
        repo_dir / "third_party" / "Pi3",
        repo_dir / "Pi3",
        workspace_root / "Pi3",
    ]
    pi3_dir = next((str(p) for p in pi3_candidates if p.is_dir()), str(pi3_candidates[0]))

    ckpt_candidates = [
        Path(p).expanduser()
        for p in (cfg.ckpt_path, os.environ.get("PI3_CKPT", ""))
        if p
    ] + [
        repo_dir / "weights" / "pi3" / "model.safetensors",
        repo_dir / "weight" / "pi3" / "model.safetensors",
        workspace_root / "weight" / "pi3" / "model.safetensors",
    ]
    ckpt_path = next((str(p) for p in ckpt_candidates if p.is_file()), str(ckpt_candidates[0]))

    return pi3_dir, ckpt_path


class Pi3Runner:
    """Wrapper for Pi3X feed-forward multi-view 3D geometry inference on 4-frame windows."""

    def __init__(
        self,
        cfg: Union[Pi3Config, str, None] = None,
        *,
        device: Optional[str] = None,
        max_size: Optional[int] = None,
        ckpt_path: Optional[str] = None,
        pi3_dir: Optional[str] = None,
        model: Any = None,
    ) -> None:
        """Initialize Pi3Runner and load the Pi3X model once.

        Supports initialization either via a `Pi3Config` instance or via legacy
        `(device, max_size=720)` arguments, and accepts an optional pre-loaded/mock `model`.
        """
        if isinstance(cfg, str):
            base_cfg = Pi3Config(device=cfg)
        elif isinstance(cfg, Pi3Config):
            base_cfg = Pi3Config(
                max_size=cfg.max_size,
                ckpt_path=cfg.ckpt_path,
                pi3_dir=cfg.pi3_dir,
                device=cfg.device,
            )
        else:
            base_cfg = Pi3Config()

        if device is not None:
            base_cfg.device = device
        if max_size is not None:
            base_cfg.max_size = int(max_size)
        if ckpt_path is not None:
            base_cfg.ckpt_path = ckpt_path
        if pi3_dir is not None:
            base_cfg.pi3_dir = pi3_dir

        self.cfg = base_cfg
        self.max_size = int(base_cfg.max_size)
        self._lock = threading.RLock()

        install_svd_cpu_fallback()

        if model is not None:
            self.device = base_cfg.device
            self.model = model
            return

        import torch

        if base_cfg.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        else:
            self.device = base_cfg.device

        resolved_pi3_dir, resolved_ckpt = _resolve_pi3_paths(base_cfg)
        if resolved_pi3_dir and os.path.isdir(resolved_pi3_dir) and resolved_pi3_dir not in sys.path:
            sys.path.insert(0, resolved_pi3_dir)

        try:
            from pi3.models.pi3x import Pi3X
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                f"Failed to import Pi3X from '{resolved_pi3_dir}'. "
                "Please set Pi3Config.pi3_dir or PI3_DIR environment variable."
            ) from exc

        if not os.path.isfile(resolved_ckpt):
            raise FileNotFoundError(
                f"Pi3X checkpoint not found at '{resolved_ckpt}'. "
                "Please set Pi3Config.ckpt_path or PI3_CKPT environment variable."
            )

        self.model = Pi3X(use_multimodal=False).to(self.device).eval()
        self.model.load_state_dict(load_file(resolved_ckpt), strict=False)
        if hasattr(self.model, "disable_multimodal"):
            self.model.disable_multimodal()

    def _target_hw(self, H: int, W: int) -> Tuple[int, int]:
        """Compute ViT-compatible (multiple of 14) resized dimensions preserving aspect ratio."""
        scale = min(1.0, self.max_size / float(max(H, W)))
        h = max(14, (int(H * scale) // 14) * 14)
        w = max(14, (int(W * scale) // 14) * 14)
        return h, w

    def run(
        self,
        images_rgb: Sequence[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Run Pi3X forward inference on a window of RGB images (typically 4 frames).

        Args:
            images_rgb: Sequence of RGB uint8 images of shape (H, W, 3).

        Returns:
            Tuple of:
              - poses_c2w: List of (4, 4) float64 camera-to-world transformation matrices.
              - point_maps: List of (h_t, w_t, 3) float32/float64 local 3D point maps.
        """
        if not images_rgb:
            return [], []

        import torch

        resized: List[np.ndarray] = []
        sizes: List[Tuple[int, int]] = []
        for img in images_rgb:
            H, W = img.shape[:2]
            h, w = self._target_hw(H, W)
            resized.append(cv2.resize(img, (w, h)))
            sizes.append((h, w))

        H_max = max(h for h, _ in sizes)
        W_max = max(w for _, w in sizes)

        padded: List[np.ndarray] = []
        for img, (h, w) in zip(resized, sizes):
            if h == H_max and w == W_max:
                padded.append(img)
            else:
                p = np.zeros((H_max, W_max, 3), dtype=img.dtype)
                p[:h, :w] = img
                padded.append(p)

        tensor = torch.stack(
            [torch.from_numpy(f).float().permute(2, 0, 1) / 255.0 for f in padded],
            dim=0,
        ).unsqueeze(0).to(self.device)

        with self._lock, torch.no_grad():
            if str(self.device).startswith("cuda") and torch.cuda.is_available():
                dev_idx = torch.device(self.device).index or 0
                cc = torch.cuda.get_device_capability(dev_idx)
                dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
                with torch.amp.autocast("cuda", dtype=dtype):
                    res = self.model(imgs=tensor)
            else:
                res = self.model(imgs=tensor)

        poses_raw = res["camera_poses"][0]
        pts_raw = res["local_points"][0]
        poses = poses_raw.detach().cpu().numpy() if hasattr(poses_raw, "detach") else np.asarray(poses_raw)
        pts_all = pts_raw.detach().cpu().numpy() if hasattr(pts_raw, "detach") else np.asarray(pts_raw)

        out_poses: List[np.ndarray] = []
        out_ptmaps: List[np.ndarray] = []
        for i, (h, w) in enumerate(sizes):
            out_poses.append(np.asarray(poses[i], dtype=np.float64))
            out_ptmaps.append(np.asarray(pts_all[i, :h, :w], dtype=np.float32))
        return out_poses, out_ptmaps

    def run_window(
        self,
        images_rgb_or_win_idx: Union[Sequence[np.ndarray], int, None] = None,
        frame_indices: Optional[Sequence[int]] = None,
        stems: Optional[Sequence[str]] = None,
        images_rgb: Optional[Sequence[np.ndarray]] = None,
        *,
        window_idx: int = 0,
    ) -> WindowGeometry:
        """Run Pi3X on a 4-frame window and package the output as a WindowGeometry object.

        Supports all calling conventions:
          - `run_window(images_rgb, window_idx=..., frame_indices=..., stems=...)`
          - `run_window(window_idx, frame_indices, stems, images_rgb)`
          - `run_window(window_idx=..., frame_indices=..., stems=..., images_rgb=...)`
        """
        if images_rgb_or_win_idx is None:
            win_idx = int(window_idx)
            imgs = list(images_rgb or [])
        elif isinstance(images_rgb_or_win_idx, (int, np.integer)):
            win_idx = int(images_rgb_or_win_idx)
            imgs = list(images_rgb or [])
        else:
            win_idx = int(window_idx)
            imgs = list(images_rgb_or_win_idx)

        f_indices = [int(i) for i in frame_indices] if frame_indices is not None else list(range(len(imgs)))
        s_list = [str(s) for s in stems] if stems is not None else [f"frame_{i:04d}" for i in f_indices]
        poses_c2w, point_maps = self.run(imgs)
        return WindowGeometry(
            window_idx=win_idx,
            frame_indices=f_indices,
            stems=s_list,
            poses_c2w=poses_c2w,
            point_maps=point_maps,
        )

    def close(self) -> None:
        """Release model memory and empty CUDA cache."""
        with self._lock:
            if hasattr(self, "model") and self.model is not None:
                del self.model
                self.model = None
        gc.collect()
        try:
            import torch

            if str(self.device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
