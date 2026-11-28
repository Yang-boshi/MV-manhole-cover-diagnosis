"""Annotated image and multi-view asset sheet rendering."""

from __future__ import annotations

import argparse
import colorsys
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from mv_manhole.types import AssetDiagnosisRecord, MergedAsset, ObservationRecord

# High-contrast BGR palette (distinct hues for the first 20 assets).
_PALETTE_BGR: Tuple[Tuple[int, int, int], ...] = (
    (60, 76, 231),    # red
    (113, 204, 46),   # green
    (219, 152, 52),   # blue
    (15, 196, 241),   # yellow
    (182, 89, 155),   # purple
    (188, 188, 26),   # teal
    (34, 126, 230),   # orange
    (147, 20, 255),   # pink
    (0, 215, 255),    # gold
    (255, 255, 0),    # cyan
    (128, 0, 128),    # plum
    (50, 205, 50),    # lime
    (180, 105, 255),  # hot pink
    (255, 144, 30),   # dodger blue
    (80, 127, 255),   # coral
    (208, 224, 64),   # turquoise
    (45, 82, 160),    # sienna
    (226, 43, 138),   # violet
    (144, 238, 144),  # light green
    (173, 222, 255),  # navajo
)


def asset_color_bgr(asset_id: int) -> Tuple[int, int, int]:
    """Return a deterministic, high-contrast BGR color for an asset ID."""
    idx = abs(int(asset_id))
    if idx < len(_PALETTE_BGR):
        return _PALETTE_BGR[idx]
    hue = (idx * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(round(b * 255)), int(round(g * 255)), int(round(r * 255)))


def _text_color_for_bg(bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
    b, g, r = bgr
    lum = 0.114 * b + 0.587 * g + 0.299 * r
    return (0, 0, 0) if lum > 150 else (255, 255, 255)


def format_asset_label_lines(record: AssetDiagnosisRecord) -> List[str]:
    """Format multi-line annotation text for a diagnosed manhole cover asset."""
    if record.condition_id >= 0 and record.confidence > 0.0:
        line1 = f"ID:{record.asset_id} | {record.condition_label} ({record.confidence:.2f})"
    else:
        line1 = f"ID:{record.asset_id} | {record.condition_label}"

    if record.latitude is not None and record.longitude is not None:
        line2 = f"({record.latitude:.6f}, {record.longitude:.6f})"
    else:
        line2 = "GPS: N/A"
    return [line1, line2]


def draw_asset_box(
    image_bgr: np.ndarray,
    bbox: Tuple[float, float, float, float],
    color_bgr: Tuple[int, int, int],
    lines: Sequence[str],
) -> None:
    """Draw a colored bounding box and multi-line badge onto ``image_bgr`` in place."""
    h, w = image_bgr.shape[:2]
    scale = max(1.0, min(w, h) / 1000.0)
    box_thick = max(2, int(round(1.6 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.48, 0.44 * scale)
    text_thick = max(1, int(round(1.2 * scale)))
    pad = max(4, int(round(5 * scale)))
    line_gap = max(4, int(round(5 * scale)))

    x1 = max(0, min(w - 1, int(round(bbox[0]))))
    y1 = max(0, min(h - 1, int(round(bbox[1]))))
    x2 = max(x1 + 1, min(w, int(round(bbox[2]))))
    y2 = max(y1 + 1, min(h, int(round(bbox[3]))))

    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color_bgr, box_thick)

    if not lines:
        return

    sizes = [cv2.getTextSize(line, font, font_scale, text_thick) for line in lines]
    max_tw = max(sz[0][0] for sz in sizes)
    line_hs = [sz[0][1] + sz[1] for sz in sizes]
    badge_w = min(w, max_tw + 2 * pad)
    badge_h = min(h, sum(line_hs) + line_gap * (len(lines) - 1) + 2 * pad)

    bx1 = max(0, min(w - badge_w, x1))
    by1 = y1 - badge_h - box_thick
    if by1 < 0:
        # Not enough room above the box; place below or inside top of box.
        by1 = y2 + box_thick if (y2 + box_thick + badge_h <= h) else max(0, min(h - badge_h, y1))
    bx2 = min(w, bx1 + badge_w)
    by2 = min(h, by1 + badge_h)

    cv2.rectangle(image_bgr, (bx1, by1), (bx2, by2), color_bgr, -1)
    fg = _text_color_for_bg(color_bgr)

    cur_y = by1 + pad
    for line, (txt_sz, baseline) in zip(lines, sizes):
        baseline_y = cur_y + txt_sz[1]
        cv2.putText(
            image_bgr,
            line,
            (bx1 + pad, min(by2 - 2, baseline_y)),
            font,
            font_scale,
            fg,
            text_thick,
            cv2.LINE_AA,
        )
        cur_y += txt_sz[1] + baseline + line_gap


def _render_asset_sheet(
    asset: MergedAsset,
    record: AssetDiagnosisRecord,
    out_path: Path,
    tile_size: int = 256,
) -> Optional[str]:
    """Render a multi-view ROI contact sheet for a single manhole cover asset."""
    views: List[Tuple[str, np.ndarray]] = []
    for obs, roi_path in zip(asset.observations, record.roi_paths):
        img = cv2.imread(roi_path, cv2.IMREAD_COLOR)
        if img is not None:
            views.append((obs.stem, img))

    if not views:
        for roi_path in record.roi_paths:
            img = cv2.imread(roi_path, cv2.IMREAD_COLOR)
            if img is not None:
                views.append((Path(roi_path).stem, img))

    if not views:
        return None

    color = asset_color_bgr(record.asset_id)
    cols = min(len(views), 5)
    rows = (len(views) + cols - 1) // cols
    header_h = 68
    footer_h = 26
    pad = 12
    cell_w = tile_size
    cell_h = tile_size + footer_h
    canvas_w = max(cols * cell_w + (cols + 1) * pad, 620)
    canvas_h = header_h + rows * cell_h + (rows + 1) * pad

    canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (canvas_w, header_h), color, -1)
    fg = _text_color_for_bg(color)

    lines = format_asset_label_lines(record)
    cv2.putText(canvas, lines[0], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, fg, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{lines[1]} | views={len(views)}", (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, fg, 1, cv2.LINE_AA)

    for idx, (frame_stem, roi) in enumerate(views):
        r, c = idx // cols, idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)
        rh, rw = roi.shape[:2]
        scale = min(tile_size / max(rw, 1), tile_size / max(rh, 1))
        nw, nh = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))
        resized = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

        x_off = x0 + (tile_size - nw) // 2
        y_off = y0 + (tile_size - nh) // 2
        canvas[y_off:y_off + nh, x_off:x_off + nw] = resized
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_size, y0 + tile_size), color, 3)
        cv2.putText(
            canvas,
            f"ID:{record.asset_id} | {frame_stem}",
            (x0 + 4, y0 + tile_size + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return str(out_path)


def render_annotated_images(
    assets: Sequence[MergedAsset],
    records: Sequence[AssetDiagnosisRecord],
    output_dir: str | Path,
    image_paths: Optional[Sequence[str | Path]] = None,
    save_asset_sheets: bool = True,
) -> Dict[str, List[str]]:
    """Render annotated full UAV frames and optional per-asset ROI sheets.

    Each manhole cover asset receives a consistent distinct color, its ID
    number, predicted condition status, and geographic coordinates across every
    frame in which it appears.
    """
    out_root = Path(output_dir)
    frames_dir = out_root / "annotated_images"
    sheets_dir = out_root / "annotated_assets"
    frames_dir.mkdir(parents=True, exist_ok=True)

    rec_by_id: Dict[int, AssetDiagnosisRecord] = {r.asset_id: r for r in records}
    by_image: Dict[str, List[Tuple[int, ObservationRecord]]] = defaultdict(list)
    stem_to_path: Dict[str, str] = {}

    if image_paths:
        for p in image_paths:
            p_str = str(p)
            stem_to_path[Path(p_str).stem] = p_str
            by_image.setdefault(p_str, [])

    for asset in assets:
        for obs in asset.observations:
            img_p = obs.image_path or stem_to_path.get(obs.stem, "")
            if img_p:
                by_image[img_p].append((asset.asset_id, obs))

    annotated_frames: List[str] = []
    for img_path_str in sorted(by_image.keys(), key=lambda p: Path(p).name):
        img = cv2.imread(img_path_str, cv2.IMREAD_COLOR)
        if img is None:
            continue
        items = sorted(by_image[img_path_str], key=lambda item: item[0])
        for asset_id, obs in items:
            rec = rec_by_id.get(asset_id)
            if rec is None:
                rec = AssetDiagnosisRecord(
                    asset_id=asset_id,
                    condition_id=-1,
                    condition_label="unclassified",
                    confidence=0.0,
                    probabilities={},
                    num_views=1,
                )
            draw_asset_box(
                img,
                obs.bbox,
                asset_color_bgr(asset_id),
                format_asset_label_lines(rec),
            )

        out_path = frames_dir / f"{Path(img_path_str).stem}.jpg"
        cv2.imwrite(str(out_path), img)
        annotated_frames.append(str(out_path))

    annotated_sheets: List[str] = []
    if save_asset_sheets:
        for asset in sorted(assets, key=lambda a: a.asset_id):
            rec = rec_by_id.get(asset.asset_id)
            if rec is None:
                continue
            sheet_path = sheets_dir / f"asset_{asset.asset_id:04d}.jpg"
            rendered = _render_asset_sheet(asset, rec, sheet_path)
            if rendered is not None:
                annotated_sheets.append(rendered)

    return {
        "annotated_images": annotated_frames,
        "annotated_assets": annotated_sheets,
    }


def save_asset_observations_index(
    assets: Sequence[MergedAsset],
    output_dir: str | Path,
) -> str:
    """Persist per-asset observation bounding boxes so visualization can be re-run offline."""
    out_path = Path(output_dir) / "assets_observations.json"
    payload = [
        {
            "asset_id": a.asset_id,
            "latitude": a.latitude,
            "longitude": a.longitude,
            "altitude": a.altitude,
            "observations": [
                {
                    "obs_id": o.obs_id,
                    "frame_idx": o.frame_idx,
                    "stem": o.stem,
                    "image_path": o.image_path,
                    "u": o.u,
                    "v": o.v,
                    "bbox": list(o.bbox),
                    "score": o.score,
                    "center_weight": o.center_weight,
                }
                for o in a.observations
            ],
        }
        for a in sorted(assets, key=lambda x: x.asset_id)
    ]
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return str(out_path)


def _cli() -> int:
    ap = argparse.ArgumentParser("Re-render annotated UAV images from pipeline outputs")
    ap.add_argument("--output-dir", required=True, help="Pipeline output directory")
    ap.add_argument("--no-sheets", action="store_true", help="Skip per-asset ROI sheets")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    obs_path = out_dir / "assets_observations.json"
    rec_path = out_dir / "assets_diagnosis.json"
    if not obs_path.is_file() or not rec_path.is_file():
        raise FileNotFoundError(f"Expected assets_observations.json and assets_diagnosis.json in {out_dir}")

    with obs_path.open("r", encoding="utf-8") as f:
        raw_assets = json.load(f)
    with rec_path.open("r", encoding="utf-8") as f:
        raw_records = json.load(f)

    assets = [
        MergedAsset(
            asset_id=int(a["asset_id"]),
            latitude=a.get("latitude"),
            longitude=a.get("longitude"),
            altitude=a.get("altitude"),
            observations=[
                ObservationRecord(
                    obs_id=int(o["obs_id"]),
                    frame_idx=int(o["frame_idx"]),
                    stem=str(o["stem"]),
                    image_path=str(o["image_path"]),
                    u=float(o["u"]),
                    v=float(o["v"]),
                    bbox=tuple(float(v) for v in o["bbox"]),  # type: ignore[arg-type]
                    score=float(o["score"]),
                    center_weight=float(o.get("center_weight", 1.0)),
                )
                for o in a.get("observations", [])
            ],
        )
        for a in raw_assets
    ]
    records = [
        AssetDiagnosisRecord(
            asset_id=int(r["asset_id"]),
            condition_id=int(r["condition_id"]),
            condition_label=str(r["condition_label"]),
            confidence=float(r["confidence"]),
            probabilities=dict(r.get("probabilities", {})),
            num_views=int(r["num_views"]),
            frames=list(r.get("frames", [])),
            latitude=r.get("latitude"),
            longitude=r.get("longitude"),
            altitude=r.get("altitude"),
            enu_E=r.get("enu_E"),
            enu_N=r.get("enu_N"),
            enu_U=r.get("enu_U"),
            roi_paths=list(r.get("roi_paths", [])),
        )
        for r in raw_records
    ]

    rendered = render_annotated_images(
        assets=assets,
        records=records,
        output_dir=out_dir,
        save_asset_sheets=not args.no_sheets,
    )
    print(f"Rendered {len(rendered['annotated_images'])} annotated frames and {len(rendered['annotated_assets'])} asset sheets -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
