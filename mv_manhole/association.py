"""Within-window 3D DBSCAN clustering, incremental cross-window merging, and ROI extraction.

Implements Paper Section 3.3.3 (Within-window clustering, Equation 4) and Section 3.3.4
(Cross-window asset merging, Equation 5) with streaming active-asset eviction and
shared-frame observation de-duplication.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from mv_manhole.config import AssocConfig
from mv_manhole.geometry import local_to_world, sample_point_map
from mv_manhole.types import (
    FrameDetections,
    LocalCluster,
    MergedAsset,
    ObservationRecord,
    WindowGeometry,
)


def compute_center_weight(
    u: float,
    v: float,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> float:
    """Compute Gaussian spatial weight from the camera principal point (Paper Eq. 4).

    Implements:
        w(u, v) = exp( -((u - c_x)^2 + (v - c_y)^2) / (2 * (0.6 * max(c_x, c_y))^2) )

    If `cx` or `cy` is not provided, <= 0, or exceeds the provided image dimensions
    `(width, height)` (for instance when running with default 6144x4096 intrinsics on
    resized or synthetic images), cleanly falls back to the image center `(width/2, height/2)`.
    """
    use_cx = float(cx) if (cx is not None and cx > 0) else None
    use_cy = float(cy) if (cy is not None and cy > 0) else None

    if width is not None and height is not None and width > 0 and height > 0:
        if use_cx is None or use_cy is None or use_cx > float(width) or use_cy > float(height):
            use_cx = float(width) / 2.0
            use_cy = float(height) / 2.0

    if use_cx is None or use_cy is None:
        use_cx = 3101.86 if use_cx is None else use_cx
        use_cy = 2087.80 if use_cy is None else use_cy

    sigma = 0.6 * max(use_cx, use_cy)
    if sigma <= 1e-12:
        return 1.0
    r2 = (float(u) - use_cx) ** 2 + (float(v) - use_cy) ** 2
    return float(math.exp(-r2 / (2.0 * sigma * sigma)))


def center_weight(
    first: Union[Mapping[str, float], float],
    second: float,
    third: Optional[float] = None,
    *,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> float:
    """Compute center weight supporting both `(u, v, cx=..., cy=...)` and legacy `(K_dict, u, v)`."""
    if isinstance(first, Mapping):
        if third is None:
            raise ValueError("Legacy center_weight(K, u, v) requires u and v arguments")
        k_cx = float(first.get("cx", 3101.86))
        k_cy = float(first.get("cy", 2087.80))
        return compute_center_weight(float(second), float(third), cx=k_cx, cy=k_cy, width=width, height=height)
    use_cx = float(third) if (third is not None and cx is None) else cx
    return compute_center_weight(float(first), float(second), cx=use_cx, cy=cy, width=width, height=height)


def weighted_centroid(points_3d: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute spatially weighted 3D centroid of a cluster of observations."""
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points_3d of shape (N, 3), got {pts.shape}")
    if len(pts) == 0:
        return np.zeros(3, dtype=np.float64)
    if weights is None:
        return pts.mean(axis=0).astype(np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(w) != len(pts):
        raise ValueError(f"Length mismatch between points_3d ({len(pts)}) and weights ({len(w)})")
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return pts.mean(axis=0).astype(np.float64)
    return ((pts * w[:, None]).sum(axis=0) / w_sum).astype(np.float64)


def dbscan_3d(points: np.ndarray, eps: float = 0.04, min_samples: int = 2) -> np.ndarray:
    """Run 3D Euclidean DBSCAN clustering (Paper Sec 3.3.3).

    Args:
        points: Array of shape (N, 3) containing 3D points in window world coordinates.
        eps: Neighborhood radius in Pi3 local world units (default 0.04).
        min_samples: Minimum number of points to form a core point (default 2).

    Returns:
        1D int32 array of length N with cluster labels (0, 1, ...) and -1 for noise.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {pts.shape}")
    n = pts.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32)

    labels = -np.ones(n, dtype=np.int32)
    visited = np.zeros(n, dtype=bool)

    def region_query(idx: int) -> np.ndarray:
        dists = np.linalg.norm(pts - pts[idx], axis=1)
        return np.where(dists <= eps)[0]

    cid = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neigh = region_query(i)
        if neigh.size < min_samples:
            continue
        labels[i] = cid
        seeds = list(neigh.tolist())
        seed_set = set(seeds)
        while seeds:
            j = seeds.pop()
            seed_set.discard(j)
            if not visited[j]:
                visited[j] = True
                neigh2 = region_query(j)
                if neigh2.size >= min_samples:
                    for k in neigh2.tolist():
                        if not visited[k] and k not in seed_set:
                            seeds.append(k)
                            seed_set.add(k)
            if labels[j] == -1:
                labels[j] = cid
        cid += 1
    return labels


# Alias for backward compatibility
dbscan = dbscan_3d


def associate_window(
    frame_detections: Sequence[FrameDetections],
    window_geometry: WindowGeometry,
    cfg: Optional[AssocConfig] = None,
) -> List[LocalCluster]:
    """Cluster candidate observations within a 4-frame window in 3D world space (Paper Sec 3.3.3).

    Steps:
      1. Sample each detection centroid from its frame's Pi3 point map (Eq. 2).
      2. Transform local 3D points into the shared window world coordinate system (Eq. 3).
      3. Cluster 3D points using DBSCAN(eps=0.04, min_samples=2).
      4. Retain clusters supported by at least `min_views_keep` (2) distinct source frames.
      5. Compute Gaussian center weights (Eq. 4) and weighted 3D cluster centroid.

    Args:
        frame_detections: Sequence of FrameDetections for the frames in the window.
        window_geometry: WindowGeometry containing poses_c2w and point_maps for the window.
        cfg: AssocConfig parameters (uses defaults if None).

    Returns:
        List of retained LocalCluster instances for this window.
    """
    assoc_cfg = cfg or AssocConfig()
    if not frame_detections or not window_geometry.poses_c2w or not window_geometry.point_maps:
        return []

    # Build lookup from frame_idx or stem or positional index to (pose_c2w, point_map)
    geom_by_frame_idx: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    geom_by_stem: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    n_geom = min(len(window_geometry.poses_c2w), len(window_geometry.point_maps))
    for i in range(n_geom):
        pose = window_geometry.poses_c2w[i]
        ptmap = window_geometry.point_maps[i]
        if i < len(window_geometry.frame_indices):
            geom_by_frame_idx[int(window_geometry.frame_indices[i])] = (pose, ptmap)
        if i < len(window_geometry.stems):
            geom_by_stem[str(window_geometry.stems[i])] = (pose, ptmap)

    observations: List[ObservationRecord] = []
    points_world: List[np.ndarray] = []
    obs_counter = 0

    for pos_idx, fd in enumerate(frame_detections):
        if fd.frame_idx in geom_by_frame_idx:
            pose_c2w, ptmap = geom_by_frame_idx[fd.frame_idx]
        elif fd.stem in geom_by_stem:
            pose_c2w, ptmap = geom_by_stem[fd.stem]
        elif pos_idx < n_geom:
            pose_c2w = window_geometry.poses_c2w[pos_idx]
            ptmap = window_geometry.point_maps[pos_idx]
        else:
            continue

        h_orig = int(fd.height) if fd.height > 0 else int(ptmap.shape[0])
        w_orig = int(fd.width) if fd.width > 0 else int(ptmap.shape[1])

        for det in fd.detections:
            pt_local = sample_point_map(ptmap, det.cx, det.cy, h_orig, w_orig)
            pt_world = local_to_world(pt_local, pose_c2w)
            if assoc_cfg.use_center_weight:
                cw = compute_center_weight(
                    det.cx,
                    det.cy,
                    cx=assoc_cfg.cx,
                    cy=assoc_cfg.cy,
                    width=w_orig,
                    height=h_orig,
                )
            else:
                cw = 1.0

            obs = ObservationRecord(
                obs_id=obs_counter,
                frame_idx=int(fd.frame_idx),
                stem=str(fd.stem),
                image_path=str(fd.image_path),
                u=float(det.cx),
                v=float(det.cy),
                bbox=(float(det.x1), float(det.y1), float(det.x2), float(det.y2)),
                score=float(det.score),
                center_weight=float(cw),
                point_world=pt_world,
            )
            observations.append(obs)
            points_world.append(pt_world)
            obs_counter += 1

    if not observations:
        return []

    pts_arr = np.stack(points_world, axis=0).astype(np.float64)
    labels = dbscan_3d(pts_arr, eps=assoc_cfg.eps, min_samples=assoc_cfg.min_samples)

    unique_cids = sorted(set(int(x) for x in labels.tolist()) - {-1})
    retained_clusters: List[LocalCluster] = []

    for cid in unique_cids:
        member_indices = [i for i, lbl in enumerate(labels) if int(lbl) == cid]
        cluster_obs = [observations[i] for i in member_indices]

        # Count distinct source frames supporting this cluster
        distinct_frames = {
            (obs.frame_idx, obs.stem) if obs.stem else (obs.frame_idx, "")
            for obs in cluster_obs
        }
        if len(distinct_frames) < assoc_cfg.min_views_keep:
            continue

        cluster_pts = pts_arr[member_indices]
        if assoc_cfg.use_center_weight:
            weights = np.array([obs.center_weight for obs in cluster_obs], dtype=np.float64)
            centroid = weighted_centroid(cluster_pts, weights)
        else:
            centroid = cluster_pts.mean(axis=0).astype(np.float64)

        retained_clusters.append(
            LocalCluster(
                window_idx=int(window_geometry.window_idx),
                local_cluster_id=int(cid),
                centroid_world=centroid,
                observations=cluster_obs,
            )
        )

    return retained_clusters


def match_shared_frame_observations(
    left_obs: Sequence[ObservationRecord],
    right_obs: Sequence[ObservationRecord],
    px_thresh: float = 10.0,
) -> List[Tuple[int, int, float]]:
    """Match observations on a shared frame in ascending order of 2D distance under a 1-to-1 constraint.

    Implements Paper Eq. (5):
        d_ij = ||p_i^(m) - p_j^(m+1)||_2 <= tau_p

    Args:
        left_obs: Observations from window W_m on a shared source frame.
        right_obs: Observations from window W_{m+1} on the same shared source frame.
        px_thresh: Maximum centroid distance tau_p in original image pixels (default 10.0).

    Returns:
        List of matched index triples `(left_idx, right_idx, distance_px)`.
    """
    candidates: List[Tuple[float, int, int]] = []
    for i, a in enumerate(left_obs):
        for j, b in enumerate(right_obs):
            dist = math.hypot(float(a.u) - float(b.u), float(a.v) - float(b.v))
            if dist <= px_thresh:
                candidates.append((dist, i, j))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    used_left: Set[int] = set()
    used_right: Set[int] = set()
    matches: List[Tuple[int, int, float]] = []

    for dist, i, j in candidates:
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        matches.append((i, j, dist))

    return matches


def deduplicate_observations(
    observations: Sequence[ObservationRecord],
    px_thresh: float = 10.0,
) -> List[ObservationRecord]:
    """Consolidate repeated observations from the same source frame into a single observation.

    Ensures that when an asset is detected in adjacent windows on a shared source frame
    (or has duplicate detections on the same frame), only one canonical ObservationRecord
    (highest confidence score, then highest center_weight) is kept per source frame so the
    downstream diagnosis model never sees duplicate ROIs from the same image.
    """
    if not observations:
        return []

    by_frame: Dict[Tuple[int, str], List[ObservationRecord]] = defaultdict(list)
    for obs in observations:
        frame_key = (int(obs.frame_idx), str(obs.stem))
        by_frame[frame_key].append(obs)

    deduped: List[ObservationRecord] = []
    for frame_key in sorted(by_frame.keys(), key=lambda k: (k[0], k[1])):
        frame_obs = by_frame[frame_key]
        if len(frame_obs) == 1:
            deduped.append(frame_obs[0])
            continue
        # Select highest score, breaking ties by highest center_weight and lowest obs_id
        best_obs = max(
            frame_obs,
            key=lambda o: (float(o.score), float(o.center_weight), -int(o.obs_id)),
        )
        deduped.append(best_obs)

    # Secondary safety check: if any observations share frame_idx with differing stem strings
    seen_frame_idx: Set[int] = set()
    final_obs: List[ObservationRecord] = []
    for obs in sorted(deduped, key=lambda o: (o.frame_idx, -o.score, -o.center_weight, o.obs_id)):
        if obs.frame_idx in seen_frame_idx:
            continue
        seen_frame_idx.add(obs.frame_idx)
        final_obs.append(obs)

    final_obs.sort(key=lambda o: (o.frame_idx, o.stem, o.obs_id))
    return final_obs


class _UnionFind:
    """Disjoint-set data structure over `(window_idx, local_cluster_id)` nodes."""

    def __init__(self) -> None:
        self.parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.rank: Dict[Tuple[int, int], int] = {}

    def add(self, node: Tuple[int, int]) -> None:
        if node not in self.parent:
            self.parent[node] = node
            self.rank[node] = 0

    def find(self, node: Tuple[int, int]) -> Tuple[int, int]:
        self.add(node)
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        curr = node
        while curr != root:
            nxt = self.parent[curr]
            self.parent[curr] = root
            curr = nxt
        return root

    def union(self, a: Tuple[int, int], b: Tuple[int, int]) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # Keep the lexicographically earlier (window_idx, local_cluster_id) as canonical root
        if ra > rb:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def remove_nodes(self, nodes: Sequence[Tuple[int, int]]) -> None:
        for node in nodes:
            self.parent.pop(node, None)
            self.rank.pop(node, None)


class CrossWindowMerger:
    """Incremental streaming cross-window asset merger using shared-frame matching and Union-Find.

    Implements Paper Section 3.3.4:
      - Adjacent windows W_m and W_{m+1} share frames I_{2m+2} and I_{2m+3}.
      - For each shared frame, observations in retained local clusters of W_m and W_{m+1}
        are matched using 2D centroid distance d_ij <= tau_p (10.0 px), processed in
        ascending order of d_ij under a strict 1-to-1 constraint.
      - Matched pairs add an undirected edge between their local clusters in Union-Find.
      - Supports streaming active-asset eviction: components whose latest observation
        frame index falls behind the next window start (`max_frame_idx < next_window_start`)
        are finalized, de-duplicated, and yielded immediately so Stage 4 (Diagnosis) can
        run continuously without waiting for the end of the image sequence.
    """

    def __init__(
        self,
        cfg: Optional[AssocConfig] = None,
        *,
        px_thresh: Optional[float] = None,
        min_views_keep: Optional[int] = None,
    ) -> None:
        self.cfg = cfg or AssocConfig()
        self.px_thresh = float(px_thresh if px_thresh is not None else self.cfg.cross_window_px_thresh)
        self.min_views_keep = int(min_views_keep if min_views_keep is not None else self.cfg.min_views_keep)

        self._uf = _UnionFind()
        self._clusters: Dict[Tuple[int, int], LocalCluster] = {}
        self._enu_coords: Dict[Tuple[int, int], np.ndarray] = {}
        self._window_nodes: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self._next_asset_id: int = 0
        self._latest_window_idx: Optional[int] = None

    @staticmethod
    def _frame_keys_for_obs(obs: ObservationRecord) -> List[Tuple[str, Any]]:
        keys: List[Tuple[str, Any]] = [("idx", int(obs.frame_idx))]
        if obs.stem:
            keys.append(("stem", str(obs.stem)))
        return keys

    def add_window(
        self,
        window_idx: int,
        local_clusters: Sequence[LocalCluster],
        enu_by_cluster: Optional[Mapping[int, np.ndarray]] = None,
    ) -> int:
        """Add a window's retained local clusters and link with the adjacent previous window.

        Args:
            window_idx: Index of the current window m.
            local_clusters: Retained LocalClusters produced by `associate_window`.
            enu_by_cluster: Optional mapping `local_cluster_id -> enu_coord (3,)` from Sim(3) anchoring.

        Returns:
            Number of cross-window cluster links added for this window.
        """
        win_idx = int(window_idx)
        enu_map = enu_by_cluster or {}

        curr_nodes: List[Tuple[int, int]] = []
        for cluster in local_clusters:
            if not cluster.observations:
                continue
            distinct_frames = {
                (o.frame_idx, o.stem) if o.stem else (o.frame_idx, "")
                for o in cluster.observations
            }
            if len(distinct_frames) < self.min_views_keep:
                continue
            node = (win_idx, int(cluster.local_cluster_id))
            self._uf.add(node)
            self._clusters[node] = cluster
            if int(cluster.local_cluster_id) in enu_map and enu_map[int(cluster.local_cluster_id)] is not None:
                self._enu_coords[node] = np.asarray(
                    enu_map[int(cluster.local_cluster_id)], dtype=np.float64
                )
            curr_nodes.append(node)

        self._window_nodes[win_idx].extend(curr_nodes)

        # Link only with adjacent previous window (win_idx - 1) as specified in Paper Sec 3.3.4
        prev_win_idx = win_idx - 1
        links_added = 0
        if prev_win_idx in self._window_nodes and curr_nodes:
            links_added = self._link_adjacent_windows(prev_win_idx, win_idx)

        self._latest_window_idx = win_idx
        return links_added

    def _link_adjacent_windows(self, left_win_idx: int, right_win_idx: int) -> int:
        """Match observations on shared source frames between adjacent windows W_m and W_{m+1}."""
        left_nodes = [n for n in self._window_nodes.get(left_win_idx, []) if n in self._clusters]
        right_nodes = [n for n in self._window_nodes.get(right_win_idx, []) if n in self._clusters]
        if not left_nodes or not right_nodes:
            return 0

        # Group observations by shared frame identifier (frame_idx, with stem fallback)
        left_by_frame: Dict[int, List[Tuple[ObservationRecord, Tuple[int, int]]]] = defaultdict(list)
        right_by_frame: Dict[int, List[Tuple[ObservationRecord, Tuple[int, int]]]] = defaultdict(list)
        left_by_stem: Dict[str, List[Tuple[ObservationRecord, Tuple[int, int]]]] = defaultdict(list)
        right_by_stem: Dict[str, List[Tuple[ObservationRecord, Tuple[int, int]]]] = defaultdict(list)

        for node in left_nodes:
            for obs in self._clusters[node].observations:
                left_by_frame[int(obs.frame_idx)].append((obs, node))
                if obs.stem:
                    left_by_stem[str(obs.stem)].append((obs, node))

        for node in right_nodes:
            for obs in self._clusters[node].observations:
                right_by_frame[int(obs.frame_idx)].append((obs, node))
                if obs.stem:
                    right_by_stem[str(obs.stem)].append((obs, node))

        shared_frame_indices = sorted(set(left_by_frame.keys()) & set(right_by_frame.keys()))
        links_added = 0

        if shared_frame_indices:
            frame_groups = [
                (left_by_frame[f_idx], right_by_frame[f_idx]) for f_idx in shared_frame_indices
            ]
        else:
            shared_stems = sorted(set(left_by_stem.keys()) & set(right_by_stem.keys()))
            frame_groups = [
                (left_by_stem[s], right_by_stem[s]) for s in shared_stems
            ]

        for left_items, right_items in frame_groups:
            left_obs = [item[0] for item in left_items]
            right_obs = [item[0] for item in right_items]
            matches = match_shared_frame_observations(left_obs, right_obs, px_thresh=self.px_thresh)
            for i_left, i_right, _dist in matches:
                node_a = left_items[i_left][1]
                node_b = right_items[i_right][1]
                if self._uf.find(node_a) != self._uf.find(node_b):
                    links_added += 1
                self._uf.union(node_a, node_b)

        return links_added

    def _build_merged_asset(self, component_nodes: Sequence[Tuple[int, int]]) -> MergedAsset:
        """Consolidate a connected component of local clusters into a de-duplicated MergedAsset."""
        sorted_nodes = sorted(component_nodes)
        all_obs: List[ObservationRecord] = []
        enu_list: List[np.ndarray] = []

        for node in sorted_nodes:
            cluster = self._clusters[node]
            all_obs.extend(cluster.observations)
            if node in self._enu_coords:
                enu_list.append(self._enu_coords[node])

        dedup_obs = deduplicate_observations(all_obs, px_thresh=self.px_thresh)
        # Re-index obs_id sequentially within the merged asset
        cleaned_obs: List[ObservationRecord] = []
        for idx, obs in enumerate(dedup_obs):
            cleaned_obs.append(
                ObservationRecord(
                    obs_id=idx,
                    frame_idx=obs.frame_idx,
                    stem=obs.stem,
                    image_path=obs.image_path,
                    u=obs.u,
                    v=obs.v,
                    bbox=obs.bbox,
                    score=obs.score,
                    center_weight=obs.center_weight,
                    point_world=obs.point_world,
                )
            )

        mean_enu: Optional[np.ndarray] = None
        if enu_list:
            mean_enu = np.mean(np.stack(enu_list, axis=0), axis=0).astype(np.float64)

        asset = MergedAsset(
            asset_id=self._next_asset_id,
            observations=cleaned_obs,
            window_clusters=list(sorted_nodes),
            enu_coords=enu_list,
            mean_enu=mean_enu,
            latitude=None,
            longitude=None,
            altitude=None,
        )
        self._next_asset_id += 1
        return asset

    def _active_components(self) -> List[List[Tuple[int, int]]]:
        """Return active connected components ordered by their earliest (window_idx, local_cluster_id)."""
        comps: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
        for node in list(self._clusters.keys()):
            root = self._uf.find(node)
            comps[root].append(node)
        return sorted((sorted(nodes) for nodes in comps.values()), key=lambda nodes: nodes[0])

    def advance_window(
        self,
        window_idx: int,
        local_clusters: Sequence[LocalCluster],
        enu_by_cluster: Optional[Mapping[int, np.ndarray]] = None,
        next_window_start: Optional[int] = None,
    ) -> List[MergedAsset]:
        """Process a newly arrived window and evict/finalize assets behind the active window horizon.

        An active connected component can no longer be extended by future windows once:
          - its latest window index is strictly less than `window_idx` (since cross-window links
            only connect adjacent windows W_m and W_{m+1}), OR
          - its maximum observation `frame_idx` is strictly less than `next_window_start`
            (`max_frame_idx <= next_window_start - 1`).

        When `next_window_start` is provided, a component is finalized iff it has no cluster
        in `window_idx` that contains any frame `>= next_window_start` (i.e., its latest
        observation `frame_idx < next_window_start`).

        Args:
            window_idx: Index of the newly arrived window.
            local_clusters: Retained LocalClusters for `window_idx`.
            enu_by_cluster: Optional mapping `local_cluster_id -> enu_coord (3,)`.
            next_window_start: Minimum frame index of the next window W_{m+1}. If omitted,
                inferred from the current window's frames (current_window_min_frame).

        Returns:
            List of newly finalized MergedAsset instances ready for ROI extraction and diagnosis.
        """
        self.add_window(window_idx, local_clusters, enu_by_cluster=enu_by_cluster)

        if next_window_start is None:
            curr_frames = [
                obs.frame_idx
                for c in local_clusters
                for obs in c.observations
            ]
            if curr_frames:
                # Standard window stride=2: frames < min(curr_frames) cannot appear in W_m or later
                cutoff_frame = min(curr_frames)
            else:
                cutoff_frame = -1
        else:
            cutoff_frame = int(next_window_start)

        ready_assets: List[MergedAsset] = []
        for comp_nodes in self._active_components():
            max_win = max(n[0] for n in comp_nodes)
            max_frame = max(
                obs.frame_idx
                for n in comp_nodes
                for obs in self._clusters[n].observations
            )
            # Evict component if all its observations are strictly before cutoff_frame,
            # or if it has no presence in the current window (cannot link to window_idx + 1).
            if max_frame < cutoff_frame or max_win < int(window_idx):
                asset = self._build_merged_asset(comp_nodes)
                ready_assets.append(asset)
                self._evict_nodes(comp_nodes)

        return ready_assets

    def _evict_nodes(self, nodes: Sequence[Tuple[int, int]]) -> None:
        self._uf.remove_nodes(nodes)
        for node in nodes:
            self._clusters.pop(node, None)
            self._enu_coords.pop(node, None)
            win_list = self._window_nodes.get(node[0])
            if win_list is not None:
                if node in win_list:
                    win_list.remove(node)
                if not win_list:
                    self._window_nodes.pop(node[0], None)

    def flush_all(self) -> List[MergedAsset]:
        """Finalize and yield all remaining active connected components at sequence end."""
        remaining_assets: List[MergedAsset] = []
        for comp_nodes in self._active_components():
            asset = self._build_merged_asset(comp_nodes)
            remaining_assets.append(asset)
            self._evict_nodes(comp_nodes)
        return remaining_assets


def extract_roi_bbox(
    image_bgr: np.ndarray,
    bbox_or_x1: Union[Sequence[float], float],
    y1: Optional[float] = None,
    x2: Optional[float] = None,
    y2: Optional[float] = None,
    padding: int = 20,
    max_side: int = 0,
) -> Optional[np.ndarray]:
    """Crop a square ROI centered on a detection bounding box with boundary-shift clamping.

    Supports both calling conventions:
      - `extract_roi_bbox(image_bgr, (x1, y1, x2, y2), padding=20, max_side=0)`
      - `extract_roi_bbox(image_bgr, x1, y1, x2, y2, padding=20, max_side=0)`

    Args:
        image_bgr: Source BGR image array of shape (H, W, 3).
        bbox_or_x1: Either a 4-element `(x1, y1, x2, y2)` sequence or float `x1`.
        y1, x2, y2: Remaining box coordinates when called with 4 separate floats.
        padding: Context padding in pixels added around half of the max box side (default 20).
        max_side: Optional upper bound on the square crop side in pixels (0 = no limit).

    Returns:
        Cropped BGR image `np.ndarray`, or `None` if image or box is invalid.
    """
    if image_bgr is None or image_bgr.size == 0:
        return None

    if isinstance(bbox_or_x1, (tuple, list, np.ndarray)):
        if len(bbox_or_x1) < 4:
            raise ValueError(f"Expected bbox of length 4, got {bbox_or_x1}")
        bx1, by1, bx2, by2 = (
            float(bbox_or_x1[0]),
            float(bbox_or_x1[1]),
            float(bbox_or_x1[2]),
            float(bbox_or_x1[3]),
        )
        # Allow callers passing padding/max_side positionally after bbox:
        # extract_roi_bbox(img, bbox, 20, 0)
        if y1 is not None:
            padding = int(y1)
        if x2 is not None:
            max_side = int(x2)
    else:
        if y1 is None or x2 is None or y2 is None:
            raise ValueError("Must provide either a 4-tuple bbox or (x1, y1, x2, y2)")
        bx1, by1, bx2, by2 = float(bbox_or_x1), float(y1), float(x2), float(y2)

    H, W = image_bgr.shape[:2]
    if H <= 0 or W <= 0:
        return None

    cx = (bx1 + bx2) / 2.0
    cy = (by1 + by2) / 2.0
    half_w = max(bx2 - bx1, by2 - by1) / 2.0 + float(padding)
    side = max(1, int(2.0 * half_w))
    if max_side > 0 and side > max_side:
        side = int(max_side)
    half_w = side / 2.0

    x1_c = int(cx - half_w)
    y1_c = int(cy - half_w)
    x2_c = x1_c + side
    y2_c = y1_c + side

    if x1_c < 0:
        x2_c -= x1_c
        x1_c = 0
    if y1_c < 0:
        y2_c -= y1_c
        y1_c = 0
    if x2_c > W:
        x1_c -= x2_c - W
        x2_c = W
    if y2_c > H:
        y1_c -= y2_c - H
        y2_c = H

    x1_c = max(0, x1_c)
    y1_c = max(0, y1_c)
    x2_c = min(W, x2_c)
    y2_c = min(H, y2_c)
    if x2_c <= x1_c or y2_c <= y1_c:
        return None

    return image_bgr[y1_c:y2_c, x1_c:x2_c].copy()


def save_asset_rois(
    asset: MergedAsset,
    output_dir: Union[str, Path],
    padding: int = 20,
    max_side: int = 0,
    image_cache: Optional[Dict[str, np.ndarray]] = None,
) -> List[str]:
    """Crop and save de-duplicated ROI images for a MergedAsset to disk.

    Args:
        asset: Finalized MergedAsset with de-duplicated observations.
        output_dir: Base output directory (saves to `<output_dir>/asset_<id:04d>/<stem>.jpg`).
        padding: Padding in pixels around bounding box (default 20).
        max_side: Maximum crop side length (0 = unlimited).
        image_cache: Optional dict caching loaded BGR images by `image_path`.

    Returns:
        List of saved ROI file paths.
    """
    base_dir = Path(output_dir)
    asset_dir = base_dir / f"asset_{asset.asset_id:04d}"
    asset_dir.mkdir(parents=True, exist_ok=True)

    dedup_obs = deduplicate_observations(asset.observations)
    saved_paths: List[str] = []

    for obs in dedup_obs:
        if not obs.image_path:
            continue
        img_bgr: Optional[np.ndarray] = None
        if image_cache is not None and obs.image_path in image_cache:
            img_bgr = image_cache[obs.image_path]
        else:
            img_bgr = cv2.imread(str(obs.image_path), cv2.IMREAD_COLOR)
            if img_bgr is not None and image_cache is not None:
                image_cache[obs.image_path] = img_bgr

        if img_bgr is None:
            continue

        roi_bgr = extract_roi_bbox(img_bgr, obs.bbox, padding=padding, max_side=max_side)
        if roi_bgr is None or roi_bgr.size == 0:
            continue

        stem_name = obs.stem or f"frame_{obs.frame_idx:04d}"
        out_path = asset_dir / f"{stem_name}.jpg"
        cv2.imwrite(str(out_path), roi_bgr)
        saved_paths.append(str(out_path))

    return saved_paths
