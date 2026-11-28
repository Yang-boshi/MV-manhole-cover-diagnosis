#!/usr/bin/env python3
"""Interactive OpenCV tool to label assets with a condition class.

Shows all ROI views of an asset as a contact sheet. Keys::

    0 intact   1 damaged   2 displaced   3 missing   s skip (not a manhole, stored as -1)
    b go back one asset    q save & quit

Labels are written atomically after every key press to ``labels.json``
(``{asset uid: class id}``) so labelling can be resumed at any time. Asset uids
match the legacy ``<scene>_asset_XXX`` naming, so existing label files keep working.

Examples::

    python scripts/label_assets.py --assets-root out/ --labels labels.json
    python scripts/label_assets.py --manifest out/records.jsonl --labels labels.json --summary
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mv_manhole.diagnosis import CLASS_NAMES, discover_assets, load_manifest_assets  # noqa: E402

SKIP = -1
KEY_TO_LABEL = {ord(str(i)): i for i in range(len(CLASS_NAMES))}
DEFAULT_CELL = 400
MAX_COLS = 4


def build_montage(image_paths: Sequence[str], cell: int = DEFAULT_CELL, max_cols: int = MAX_COLS
                  ) -> Optional[np.ndarray]:
    """Tile the ROI images into one grid image (each letter-boxed into a ``cell``² square)."""
    imgs = [img for img in (cv2.imread(p) for p in image_paths) if img is not None]
    if not imgs:
        return None
    cols = min(len(imgs), max_cols)
    rows = -(-len(imgs) // cols)
    canvas = np.full((rows * cell, cols * cell, 3), 200, dtype=np.uint8)
    for k, img in enumerate(imgs):
        h, w = img.shape[:2]
        scale = cell / max(h, w)
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
        h, w = img.shape[:2]
        y = (k // cols) * cell + (cell - h) // 2
        x = (k % cols) * cell + (cell - w) // 2
        canvas[y:y + h, x:x + w] = img
    return canvas


def load_existing(path: Path) -> Dict[str, int]:
    """Read previous labels (missing file → empty)."""
    if not path.is_file():
        return {}
    return {k: int(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def save_labels(path: Path, labels: Dict[str, int]) -> None:
    """Atomically write ``labels`` (tmp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(labels, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def print_summary(labels: Dict[str, int], total: int) -> None:
    """Print class distribution and labelling progress."""
    counts = {name: sum(1 for v in labels.values() if v == i) for i, name in enumerate(CLASS_NAMES)}
    skipped = sum(1 for v in labels.values() if v == SKIP)
    print(f"labelled {len(labels)}/{total} assets (skipped/non-manhole: {skipped})")
    for name, n in counts.items():
        print(f"  {name}: {n}")


def label_loop(assets: Dict[str, List[str]], labels: Dict[str, int], path: Path, relabel: bool) -> None:
    """Run the interactive loop, saving after every decision."""
    todo = [u for u in sorted(assets) if relabel or u not in labels]
    pos = 0
    while 0 <= pos < len(todo):
        uid = todo[pos]
        montage = build_montage(assets[uid])
        if montage is None:
            pos += 1
            continue
        print(f"[{pos + 1}/{len(todo)}] {uid}: {len(assets[uid])} views  "
              f"(0 intact, 1 damaged, 2 displaced, 3 missing, s skip, b back, q quit)")
        cv2.imshow("label_assets", montage)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            pos = max(0, pos - 1)
        elif key == ord("s"):
            labels[uid], pos = SKIP, pos + 1
        elif key in KEY_TO_LABEL:
            labels[uid] = KEY_TO_LABEL[key]
            print(f"  -> {CLASS_NAMES[labels[uid]]}")
            pos += 1
        save_labels(path, labels)
    cv2.destroyAllWindows()
    save_labels(path, labels)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets-root", default="", help="folder with asset_*/ ROI dirs (new or legacy layout)")
    ap.add_argument("--manifest", default="", help="pipeline records JSON/JSONL with asset_id + roi_paths")
    ap.add_argument("--labels", default="labels.json", help="label file to create / resume")
    ap.add_argument("--relabel", action="store_true", help="also revisit already labelled assets")
    ap.add_argument("--summary", action="store_true", help="only print progress, no GUI")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not (args.assets_root or args.manifest):
        raise SystemExit("Provide --assets-root and/or --manifest")
    assets: Dict[str, List[str]] = {}
    if args.assets_root:
        assets.update(discover_assets(args.assets_root))
    if args.manifest:
        assets.update(load_manifest_assets(args.manifest))
    path = Path(args.labels)
    labels = load_existing(path)
    stale = [u for u in labels if u not in assets]
    if stale:
        print(f"[warn] {len(stale)} labels refer to assets not found in the inputs (kept): {stale[:5]} ...")
    print_summary({u: v for u, v in labels.items() if u in assets}, len(assets))
    if args.summary:
        return 0
    label_loop(assets, labels, path, args.relabel)
    print_summary({u: v for u, v in labels.items() if u in assets}, len(assets))
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
