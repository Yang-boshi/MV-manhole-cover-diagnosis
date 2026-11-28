#!/usr/bin/env python3
"""Train the asset-level multi-view diagnosis model (paper Sec. 3.4 / 4.1).

Defaults follow the paper: frozen encoder (default DINOv3 ViT-B/16), trainable
adapter + attention MIL + 512->128->4 head, AdamW, cross-entropy, 200 epochs,
lr 5e-4 (multi-view) or 1e-3 (``--single-frame`` baseline), one fixed
asset-level split shared by all repeated runs (``--seeds 0 1 2 3 4`` → five
runs with different initialisation and data order).

Examples::

    # fixed 80/20 asset-level split, five seeds
    python scripts/train_diagnosis.py --assets-root out/ --labels labels.json --seeds 0 1 2 3 4
    # 5-fold asset-level cross-validation, ablation without sigma_app
    python scripts/train_diagnosis.py --assets-root out/ --labels labels.json --kfold 5 --no-app-consistency
    # final model for the pipeline: train on all labelled assets
    python scripts/train_diagnosis.py --assets-root out/ --labels labels.json --full-train

Because the encoder is frozen, raw features are cached once and every
epoch/fold/seed only trains the small trainable modules. ``--augment`` re-encodes
augmented ROIs each step instead (much slower).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mv_manhole.config import DiagnosisConfig  # noqa: E402
from mv_manhole.diagnosis import (  # noqa: E402
    BACKBONE_DIMS, FrozenEncoder, MultiViewDiagnosisModel, class_name, classification_metrics,
    discover_assets, load_labels, load_manifest_assets, load_views, pad_bags, save_checkpoint)

logger = logging.getLogger("train_diagnosis")
LR_MULTI, LR_SINGLE = 5e-4, 1e-3
METRIC_KEYS = ("accuracy", "balanced_accuracy", "macro_f1")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment_roi(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Random rotation (±15°) and brightness jitter (±20 %), as in the legacy trainer."""
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-15, 15), 1.0)
    img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:
        img = np.clip(img.astype(np.float32) * (1.0 + rng.uniform(-0.2, 0.2)), 0, 255).astype(np.uint8)
    return img


class BagProvider:
    """Serves one ``[N, D]`` raw-feature bag per asset.

    Without augmentation the frozen-encoder features are computed once and
    cached; with ``augment`` the cached ROI images are augmented and re-encoded
    on every call (training only).
    """

    def __init__(self, assets: Dict[str, List[str]], encode: Callable[[Sequence[np.ndarray]], torch.Tensor],
                 augment: bool = False) -> None:
        self.encode, self.augment = encode, augment
        self.images: Dict[str, List[np.ndarray]] = {}
        for uid, paths in assets.items():
            views = load_views(paths)
            if views:
                self.images[uid] = views
        self.features: Dict[str, torch.Tensor] = {}
        if not augment:
            logger.info("Caching frozen-encoder features for %d assets ...", len(self.images))
            self.features = {uid: self.encode(v).cpu() for uid, v in self.images.items()}

    def __contains__(self, uid: str) -> bool:
        return uid in self.images

    def bag(self, uid: str, train: bool, rng: random.Random) -> torch.Tensor:
        """Raw features for ``uid`` (augmented/re-encoded when ``train`` and ``augment``)."""
        if not self.augment:
            return self.features[uid]
        views = [augment_roi(v, rng) for v in self.images[uid]] if train else self.images[uid]
        return self.encode(views).cpu()


def select_views(bag: torch.Tensor, train: bool, rng: random.Random,
                 max_views: int, view_dropout: float) -> torch.Tensor:
    """Cap the number of views and (train only) randomly drop views, keeping at least one."""
    n = bag.shape[0]
    if max_views > 0 and n > max_views:
        idx = sorted(rng.sample(range(n), max_views)) if train else \
            np.linspace(0, n - 1, max_views).round().astype(int).tolist()
        bag, n = bag[idx], max_views
    if train and view_dropout > 0 and n > 1:
        keep = [i for i in range(n) if rng.random() > view_dropout] or [rng.randrange(n)]
        bag = bag[keep]
    return bag


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def holdout_split(ids: Sequence[str], labels: Dict[str, int], val_ratio: float,
                  seed: int) -> Tuple[List[str], List[str]]:
    """Stratified asset-level hold-out split (falls back to random if a class is too small)."""
    from sklearn.model_selection import train_test_split
    ys = [labels[i] for i in ids]
    try:
        tr, va = train_test_split(list(ids), test_size=val_ratio, random_state=seed, stratify=ys)
    except ValueError:
        tr, va = train_test_split(list(ids), test_size=val_ratio, random_state=seed)
    return sorted(tr), sorted(va)


def make_splits(ids: List[str], labels: Dict[str, int], args: argparse.Namespace
                ) -> List[Tuple[str, List[str], List[str]]]:
    """Return ``[(tag, train_ids, val_ids), ...]`` — identical for all training seeds."""
    if args.full_train:
        return [("full", list(ids), [])]
    if args.split_file:
        spec = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
        known = set(ids)
        return [("split", [i for i in spec["train"] if i in known], [i for i in spec["val"] if i in known])]
    if args.kfold > 1:
        from sklearn.model_selection import StratifiedKFold
        y = np.array([labels[i] for i in ids])
        counts = np.bincount(y)
        min_count = int(counts[counts > 0].min()) if counts.size else 0
        n_splits = min(args.kfold, min_count, len(ids))
        if n_splits < 2:
            raise ValueError(
                f"Need at least 2 assets in every present class for StratifiedKFold (min class count={min_count})"
            )
        if n_splits < args.kfold:
            logger.warning("Reducing kfold from %d to %d (smallest class has %d assets)",
                           args.kfold, n_splits, min_count)
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.split_seed)
        return [(f"fold{k}", [ids[i] for i in tr], [ids[i] for i in va])
                for k, (tr, va) in enumerate(folds.split(ids, y))]
    train_ids, val_ids = holdout_split(ids, labels, args.val_ratio, args.split_seed)
    if args.save_split:
        Path(args.save_split).write_text(json.dumps({"train": train_ids, "val": val_ids}, indent=2))
    return [("holdout", train_ids, val_ids)]


def oversample(ids: Sequence[str], labels: Dict[str, int], rng: random.Random) -> List[str]:
    """Repeat minority-class assets so every class approaches the majority count."""
    counts: Dict[int, int] = {}
    for i in ids:
        counts[labels[i]] = counts.get(labels[i], 0) + 1
    top = max(counts.values())
    expanded = [i for i in ids for _ in range(max(1, top // counts[labels[i]]))]
    rng.shuffle(expanded)
    return expanded


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------
def make_batch(ids: Sequence[str], provider: BagProvider, labels: Dict[str, int], train: bool,
               rng: random.Random, args: argparse.Namespace, device: torch.device
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad the selected bags of ``ids`` into ``(feats, mask, targets)`` on ``device``."""
    bags = [select_views(provider.bag(i, train, rng), train, rng, args.max_views, args.view_dropout)
            for i in ids]
    feats, mask = pad_bags(bags)
    targets = torch.tensor([labels[i] for i in ids], device=device)
    return feats.to(device), mask.to(device), targets


def compute_loss(logits: torch.Tensor, mask: torch.Tensor, targets: torch.Tensor,
                 weight: Optional[torch.Tensor]) -> torch.Tensor:
    """Cross-entropy: per asset (multi) or per valid view with the asset label (single-frame)."""
    if logits.dim() == 3:
        flat_targets = targets.unsqueeze(1).expand_as(mask)[mask]
        return F.cross_entropy(logits[mask], flat_targets, weight=weight)
    return F.cross_entropy(logits, targets, weight=weight)


@torch.no_grad()
def evaluate(model: MultiViewDiagnosisModel, ids: Sequence[str], provider: BagProvider,
             labels: Dict[str, int], args: argparse.Namespace, device: torch.device) -> Dict:
    """Asset-level metrics on ``ids``.

    In ``single`` mode, computes majority voting across all ROIs AND repeats
    random single-ROI selection ``args.single_eval_trials`` (default 5) times
    per paper Sec. 4.1, storing the averaged metrics under ``single_random``.
    """
    model.eval()
    rng = random.Random(0)
    preds: List[int] = []
    per_asset_logits: List[torch.Tensor] = []
    for start in range(0, len(ids), args.batch_size):
        chunk = ids[start:start + args.batch_size]
        feats, mask, _ = make_batch(chunk, provider, labels, False, rng, args, device)
        logits, _ = model.forward_features(feats, mask)
        preds += model.asset_probabilities(logits, mask).argmax(-1).tolist()
        if model.mode == "single":
            for b in range(logits.shape[0]):
                per_asset_logits.append(logits[b, mask[b]].cpu())

    y_true = [labels[i] for i in ids]
    metrics = classification_metrics(y_true, preds, args.num_classes)
    if model.mode == "single" and per_asset_logits:
        n_trials = max(1, int(getattr(args, "single_eval_trials", 5)))
        trials = []
        for trial in range(n_trials):
            t_rng = random.Random(trial)
            rand_preds = [int(lg[t_rng.randrange(lg.shape[0])].argmax()) for lg in per_asset_logits]
            trials.append(classification_metrics(y_true, rand_preds, args.num_classes))
        metrics["single_random"] = {
            **{k: float(np.mean([t[k] for t in trials])) for k in METRIC_KEYS},
            "std": {k: float(np.std([t[k] for t in trials])) for k in METRIC_KEYS},
            "trials": n_trials,
        }
    return metrics


def run_one(tag: str, seed: int, train_ids: List[str], val_ids: List[str], provider: BagProvider,
            labels: Dict[str, int], make_model: Callable[[], MultiViewDiagnosisModel],
            args: argparse.Namespace, device: torch.device, save_dir: Path) -> Dict:
    """Train one model for ``args.epochs`` and checkpoint it (last epoch, or best val with ``--select-best``)."""
    seed_everything(seed)
    rng = random.Random(seed)
    model = make_model()
    lr = args.lr or (LR_SINGLE if args.single_frame else LR_MULTI)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    weight = None
    if args.class_weighted_loss:
        counts = np.maximum(np.bincount([labels[i] for i in train_ids], minlength=args.num_classes), 1)
        weight = torch.tensor(counts.sum() / (args.num_classes * counts), dtype=torch.float32, device=device)

    ckpt_path = save_dir / f"seed{seed}_{tag}.pt"
    best_score, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = oversample(train_ids, labels, rng) if args.oversample else list(train_ids)
        rng.shuffle(order)
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            feats, mask, targets = make_batch(order[start:start + args.batch_size], provider, labels,
                                              True, rng, args, device)
            logits, _ = model.forward_features(feats, mask)
            loss = compute_loss(logits, mask, targets, weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(targets)
        if val_ids and (epoch % args.log_every == 0 or epoch in (1, args.epochs)):
            val = evaluate(model, val_ids, provider, labels, args, device)
            history.append({"epoch": epoch, "train_loss": total / len(order), **{k: val[k] for k in METRIC_KEYS}})
            logger.info("[%s seed=%d] epoch %3d loss=%.4f val acc=%.3f bal_acc=%.3f F1=%.3f", tag, seed,
                        epoch, total / len(order), *(val[k] for k in METRIC_KEYS))
            if args.select_best and val["accuracy"] > best_score:
                best_score, best_state = val["accuracy"], model.trainable_state_dict()

    if best_state is not None:
        model.load_trainable_state_dict(best_state)
    final = evaluate(model, val_ids, provider, labels, args, device) if val_ids else {}
    save_checkpoint(model, str(ckpt_path), embed_encoder=args.embed_encoder, seed=seed, split=tag, metrics=final,
                    train_assets=len(train_ids), args=vars(args))
    logger.info("[%s seed=%d] saved %s", tag, seed, ckpt_path)
    return {"seed": seed, "split": tag, "checkpoint": str(ckpt_path), "metrics": final, "history": history}


def summarize(runs: List[Dict]) -> Dict[str, Dict[str, float]]:
    """Mean / std of the paper metrics across runs that have validation data."""
    scored = [r["metrics"] for r in runs if r["metrics"]]
    if not scored:
        return {}
    out = {k: {"mean": float(np.mean([m[k] for m in scored])), "std": float(np.std([m[k] for m in scored]))}
           for k in METRIC_KEYS}
    sr = [m["single_random"] for m in scored if "single_random" in m]
    if sr:
        for k in METRIC_KEYS:
            out[f"single_random_{k}"] = {
                "mean": float(np.mean([m[k] for m in sr])),
                "std": float(np.std([m[k] for m in sr])),
            }
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--assets-root", default="", help="folder with asset_*/ ROI dirs (new or legacy layout)")
    g.add_argument("--manifest", default="", help="pipeline records JSON/JSONL with asset_id + roi_paths")
    g.add_argument("--labels", required=True, help="labels.json: {asset uid: 0..3, -1 = skip}")
    g = ap.add_argument_group("model")
    g.add_argument("--backbone", default="dinov3", choices=sorted(BACKBONE_DIMS))
    g.add_argument("--dinov3-dir", default="", help="local DINOv3 ViT-B/16 folder (default: auto / HF hub)")
    g.add_argument("--num-classes", type=int, default=4)
    g.add_argument("--dropout", type=float, default=0.2)
    g.add_argument("--single-frame", action="store_true", help="frame-level baseline (no MIL)")
    g.add_argument("--no-app-consistency", action="store_true", help="ablation: drop sigma_app (256->128->4)")
    g.add_argument("--pooling", default="attention", choices=["attention", "mean"])
    g.add_argument("--device", default="cuda")
    g = ap.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=200)
    g.add_argument("--lr", type=float, default=0.0, help=f"0 = paper default ({LR_MULTI} multi / {LR_SINGLE} single)")
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--batch-size", type=int, default=8, help="assets per step")
    g.add_argument("--seeds", type=int, nargs="+", default=[42], help="one training run per seed")
    g.add_argument("--oversample", action="store_true", help="repeat minority-class training assets")
    g.add_argument("--class-weighted-loss", action="store_true")
    g.add_argument("--view-dropout", type=float, default=0.0, help="per-view drop probability (train)")
    g.add_argument("--max-views", type=int, default=0, help="cap views per asset (0 = all)")
    g.add_argument("--augment", action="store_true", help="augment + re-encode ROIs each step (slow)")
    g.add_argument("--embed-encoder", action="store_true",
                   help="store frozen encoder weights in the checkpoint (offline-ready, large)")
    g.add_argument("--select-best", action="store_true",
                   help="keep best-val-accuracy epoch instead of the last (selects on the evaluation split!)")
    g.add_argument("--single-eval-trials", type=int, default=5,
                   help="random single-ROI evaluation trials averaged in --single-frame mode (paper: 5)")
    g = ap.add_argument_group("split")
    g.add_argument("--kfold", type=int, default=0, help=">1: stratified asset-level K-fold CV")
    g.add_argument("--val-ratio", type=float, default=0.3, help="hold-out validation fraction (paper: 0.3)")
    g.add_argument("--split-seed", type=int, default=0, help="seed of the (fixed) split, shared by all runs")
    g.add_argument("--split-file", default="", help='JSON {"train": [...], "val": [...]} of asset uids')
    g.add_argument("--save-split", default="", help="write the generated hold-out split here")
    g.add_argument("--full-train", action="store_true", help="train on all labelled assets, no validation")
    ap.add_argument("--save-dir", default="checkpoints/diagnosis")
    ap.add_argument("--log-every", type=int, default=10)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not (args.assets_root or args.manifest):
        raise SystemExit("Provide --assets-root and/or --manifest")

    assets: Dict[str, List[str]] = {}
    if args.assets_root:
        assets.update(discover_assets(args.assets_root))
    if args.manifest:
        assets.update(load_manifest_assets(args.manifest))
    labels = {u: c for u, c in load_labels(args.labels).items() if u in assets}
    if len(labels) < 3:
        raise SystemExit(f"Need at least 3 labelled assets with ROIs, found {len(labels)}")
    ids = sorted(labels)
    logger.info("%d labelled assets: %s", len(ids),
                {class_name(c): sum(v == c for v in labels.values()) for c in sorted(set(labels.values()))})

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    cfg = DiagnosisConfig(backbone=args.backbone, num_classes=args.num_classes,
                          use_app_consistency=not args.no_app_consistency,
                          mode="single" if args.single_frame else "multi", pooling=args.pooling,
                          dinov3_dir=args.dinov3_dir, device=str(device), dropout=args.dropout)
    encoder = FrozenEncoder(cfg.backbone, cfg.dinov3_dir).to(device)  # shared by every run
    make_model = lambda: MultiViewDiagnosisModel(replace(cfg), encoder=encoder)  # noqa: E731
    provider = BagProvider({u: assets[u] for u in ids}, make_model().encode_rois, args.augment)
    ids = [i for i in ids if i in provider]

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in args.seeds:
        for tag, train_ids, val_ids in make_splits(ids, labels, args):
            logger.info("seed=%d split=%s train=%d val=%d", seed, tag, len(train_ids), len(val_ids))
            runs.append(run_one(tag, seed, train_ids, val_ids, provider, labels, make_model,
                                args, device, save_dir))

    summary = summarize(runs)
    for key, stat in summary.items():
        logger.info("%s: %.4f ± %.4f over %d runs", key, stat["mean"], stat["std"], len(runs))
    (save_dir / "results.json").write_text(json.dumps({"args": vars(args), "runs": runs, "summary": summary},
                                                      indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
