"""Asset-level multi-view condition diagnosis (paper Sec. 3.4).

Pipeline for one asset with ``N`` de-duplicated ROI images::

    ROI_i --frozen encoder--> f_i (768/2048/1280)
          --phi_app (Linear+ReLU)--> e_i in R^256
    attention MIL:   a_i = u^T tanh(W e_i + b),  w = softmax(a),  E_app = sum w_i e_i
    variation:       sigma_app = population std of {e_i} over views (0 if N == 1)
    head:            [E_app ; sigma_app] (512) -> 128 -> 4   (ReLU + Dropout between)

Six frozen backbones share this aggregation: ``dinov3``, ``resnet50``,
``efficientnet_b0``, ``swin_t``, ``convnext_t`` and ``vit_b_16``.  Only the
adapter, the attention module and the head are trainable.  Variable-size
assets are handled with a validity mask that excludes padded views from both
the attention normalisation and the standard deviation.

Besides the model, this module hosts the helpers shared by the train / infer
scripts (checkpoint IO, asset discovery, metrics) and the
:class:`MultiViewDiagnosisPredictor` used by the streaming pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mv_manhole.config import DiagnosisConfig
from mv_manhole.types import CONDITION_LABELS

logger = logging.getLogger(__name__)

CLASS_NAMES: Tuple[str, ...] = tuple(CONDITION_LABELS)  # 0 intact, 1 damaged, 2 displaced, 3 missing
UNCERTAIN_LABEL = "uncertain"
BACKBONE_DIMS: Dict[str, int] = {
    "dinov3": 768, "resnet50": 2048, "efficientnet_b0": 1280,
    "swin_t": 768, "convnext_t": 768, "vit_b_16": 768,
}
_TORCHVISION_NAMES = {"resnet50": "resnet50", "efficientnet_b0": "efficientnet_b0",
                      "swin_t": "swin_t", "convnext_t": "convnext_tiny", "vit_b_16": "vit_b_16"}
DINOV3_HF_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
ENV_DINOV3_DIR = "DINOV3_DIR"
ROI_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CHECKPOINT_FORMAT = "mv_manhole_diagnosis_v1"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
_REPO_ROOT = Path(__file__).resolve().parents[1]
_ENCODER_PREFIXES = ("encoder.", "backbone.")  # frozen weights are never checkpointed


# ---------------------------------------------------------------------------
# Frozen encoders
# ---------------------------------------------------------------------------
def resolve_dinov3_source(dinov3_dir: str = "") -> str:
    """Return a local DINOv3 ViT-B/16 folder if one exists, else the HF hub id.

    Order: explicit argument → ``$DINOV3_DIR`` → ``<repo>/weights/dinov3_vitb16`` →
    ``<repo>/dinov3_vitb16`` → ``<repo>/../src/dinov3_vitb16``.
    """
    candidates = [Path(p).expanduser() for p in (dinov3_dir, os.environ.get(ENV_DINOV3_DIR, "")) if p]
    if candidates and not (candidates[0] / "config.json").is_file() and dinov3_dir:
        raise FileNotFoundError(f"DINOv3 directory has no config.json: {dinov3_dir}")
    candidates += [_REPO_ROOT / "weights" / "dinov3_vitb16", _REPO_ROOT / "dinov3_vitb16",
                   _REPO_ROOT.parent / "src" / "dinov3_vitb16"]
    for path in candidates:
        if (path / "config.json").is_file():
            return str(path)
    logger.warning("No local DINOv3 weights found, falling back to HF hub '%s'", DINOV3_HF_ID)
    return DINOV3_HF_ID


class FrozenEncoder(nn.Module):
    """Frozen frame-level feature extractor returning ``[B, out_dim]`` vectors."""

    def __init__(self, backbone: str, dinov3_dir: str = "", pretrained: bool = True) -> None:
        super().__init__()
        if backbone not in BACKBONE_DIMS:
            raise ValueError(f"Unknown backbone '{backbone}', choose from {sorted(BACKBONE_DIMS)}")
        self.backbone = backbone
        self.out_dim = BACKBONE_DIMS[backbone]
        self.net = self._build(backbone, dinov3_dir, pretrained)
        self.net.eval()
        for param in self.net.parameters():
            param.requires_grad = False

    @staticmethod
    def _build(backbone: str, dinov3_dir: str, pretrained: bool) -> nn.Module:
        if backbone == "dinov3":
            from transformers import AutoConfig, AutoModel
            source = resolve_dinov3_source(dinov3_dir)
            if pretrained:
                return AutoModel.from_pretrained(source)
            return AutoModel.from_config(AutoConfig.from_pretrained(source))
        import torchvision.models as tvm
        net = tvm.get_model(_TORCHVISION_NAMES[backbone], weights="DEFAULT" if pretrained else None)
        if backbone in ("resnet50",):
            net.fc = nn.Identity()
        elif backbone == "efficientnet_b0":
            net.classifier = nn.Identity()
        elif backbone == "swin_t":
            net.head = nn.Identity()
        elif backbone == "convnext_t":
            net.classifier[2] = nn.Identity()
        else:  # vit_b_16
            net.heads = nn.Identity()
        return net

    def train(self, mode: bool = True) -> "FrozenEncoder":
        """Stay in eval mode (no dropout / BN updates) whatever the parent does."""
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        out = self.net(images)
        if self.backbone == "dinov3":
            return out.last_hidden_state[:, 0]  # CLS token
        return out


# ---------------------------------------------------------------------------
# Trainable modules
# ---------------------------------------------------------------------------
def build_adapter(in_dim: int, out_dim: int, legacy: bool = False) -> nn.Sequential:
    """phi_app: ``Linear + ReLU`` (paper). ``legacy`` builds the old 2-layer MLP."""
    if legacy:
        return nn.Sequential(nn.Linear(in_dim, out_dim * 2), nn.ReLU(inplace=True),
                             nn.Linear(out_dim * 2, out_dim))
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(inplace=True))


def build_head(in_dim: int, num_classes: int, hidden: Sequence[int] = (128,),
               dropout: float = 0.2) -> nn.Sequential:
    """MLP head: ``in -> hidden... -> classes`` with ReLU + Dropout between linears."""
    layers: List[nn.Module] = []
    prev = in_dim
    for width in hidden:
        layers += [nn.Linear(prev, width), nn.ReLU(inplace=True), nn.Dropout(dropout)]
        prev = width
    layers.append(nn.Linear(prev, num_classes))
    return nn.Sequential(*layers)


def masked_population_std(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Population (biased, ``unbiased=False``) std over valid views.

    Args:
        x: ``[B, N, D]`` embeddings. mask: ``[B, N]`` bool validity.
    Returns:
        ``[B, D]``; exactly zero for assets with a single valid view.
    """
    m = mask.unsqueeze(-1).to(x.dtype)
    count = m.sum(dim=1).clamp_min(1.0)
    mean = (x * m).sum(dim=1) / count
    var = (((x - mean.unsqueeze(1)) ** 2) * m).sum(dim=1) / count
    std = torch.sqrt(var.clamp_min(0.0) + eps)
    return torch.where(mask.sum(dim=1, keepdim=True) > 1, std, torch.zeros_like(std))


class AttentionMIL(nn.Module):
    """Attention pooling ``a_i = u^T tanh(W e_i + b)`` with masked softmax.

    ``pooling="mean"`` replaces the learned weights by a uniform average (ablation).
    """

    def __init__(self, input_dim: int = 256, hidden_dim: int = 128, pooling: str = "attention") -> None:
        super().__init__()
        if pooling not in ("attention", "mean"):
            raise ValueError(f"pooling must be 'attention' or 'mean', got '{pooling}'")
        self.pooling = pooling
        self.W = nn.Linear(input_dim, hidden_dim)
        self.u = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return pooled ``[B, D]`` and view weights ``[B, N]`` (zeros on padding)."""
        if self.pooling == "mean":
            scores = torch.zeros(mask.shape, device=x.device, dtype=x.dtype)
        else:
            scores = self.u(torch.tanh(self.W(x))).squeeze(-1)
        weights = F.softmax(scores.masked_fill(~mask, float("-inf")), dim=1)
        return (weights.unsqueeze(-1) * x).sum(dim=1), weights


def pad_bags(bags: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stack variable-length ``[N_i, D]`` tensors into ``[B, Nmax, D]`` + bool mask."""
    n_max = max(b.shape[0] for b in bags)
    feats = bags[0].new_zeros((len(bags), n_max, bags[0].shape[1]))
    mask = torch.zeros((len(bags), n_max), dtype=torch.bool, device=bags[0].device)
    for i, bag in enumerate(bags):
        feats[i, :bag.shape[0]] = bag
        mask[i, :bag.shape[0]] = True
    return feats, mask


def preprocess_rois(rois: Sequence[np.ndarray], size: int = ROI_SIZE) -> torch.Tensor:
    """BGR ``uint8`` ROI crops (``cv2`` convention) -> normalised ``[N, 3, size, size]`` (CPU)."""
    tensors = []
    for roi in rois:
        if roi.ndim == 2:
            roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        elif roi.shape[2] == 4:
            roi = roi[:, :, :3]
        rgb = cv2.cvtColor(cv2.resize(roi, (size, size)), cv2.COLOR_BGR2RGB)
        tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
    batch = torch.stack(tensors)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (batch - mean) / std


class MultiViewDiagnosisModel(nn.Module):
    """Frozen encoder + trainable adapter / attention MIL / classification head.

    ``mode="multi"`` classifies the whole asset; ``mode="single"`` is the
    frame-level baseline that classifies every ROI independently.

    Args:
        cfg: :class:`DiagnosisConfig` (architecture hyper-parameters).
        pretrained: load pretrained encoder weights.
        legacy_adapter / head_hidden: reproduce the older 2-layer adapter and
            ``(256, 128)`` head so old checkpoints still load.
        encoder: optional pre-built frozen encoder exposing ``out_dim`` (tests).
    """

    def __init__(self, cfg: DiagnosisConfig, pretrained: bool = True, legacy_adapter: bool = False,
                 head_hidden: Sequence[int] = (128,), encoder: Optional[nn.Module] = None) -> None:
        super().__init__()
        if cfg.mode not in ("multi", "single"):
            raise ValueError(f"mode must be 'multi' or 'single', got '{cfg.mode}'")
        self.cfg = cfg
        self.mode = cfg.mode
        self.use_app_consistency = bool(cfg.use_app_consistency) and cfg.mode == "multi"
        self.legacy_adapter = legacy_adapter
        self.head_hidden = tuple(head_hidden)
        self.device = _resolve_device(cfg.device)

        self.encoder = encoder or FrozenEncoder(cfg.backbone, cfg.dinov3_dir, pretrained)
        self.app_adapter = build_adapter(self.encoder.out_dim, cfg.app_dim, legacy_adapter)
        head_in = cfg.app_dim * (2 if self.use_app_consistency else 1)
        self.attn_pool = AttentionMIL(cfg.app_dim, 128, cfg.pooling) if cfg.mode == "multi" else None
        self.classifier = build_head(head_in, cfg.num_classes, self.head_hidden, cfg.dropout)
        self.to(self.device)

    # -- encoder -------------------------------------------------------------
    @property
    def feature_dim(self) -> int:
        """Raw backbone feature size (768 / 2048 / 1280)."""
        return self.encoder.out_dim

    def encode_images(self, images: torch.Tensor, chunk: int = 64) -> torch.Tensor:
        """Frozen-encoder features ``[M, feature_dim]`` for preprocessed images."""
        outs = [self.encoder(images[i:i + chunk].to(self.device)) for i in range(0, len(images), chunk)]
        return torch.cat(outs, dim=0)

    def encode_rois(self, rois: Sequence[np.ndarray]) -> torch.Tensor:
        """Preprocess BGR ROI crops and run the frozen encoder."""
        return self.encode_images(preprocess_rois(rois))

    # -- trainable part ------------------------------------------------------
    def forward_features(self, feats: torch.Tensor, mask: Optional[torch.Tensor] = None
                         ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Classify from raw backbone features.

        Args:
            feats: ``[B, N, D]`` padded raw features. mask: ``[B, N]`` bool (default all valid).
        Returns:
            logits (``[B, C]`` multi, ``[B, N, C]`` single) and an aux dict
            (``e_app``, and in multi mode ``attn_weights``, ``mean_app``, ``std_app``).
        """
        feats = feats.to(self.device)
        if mask is None:
            mask = torch.ones(feats.shape[:2], dtype=torch.bool, device=self.device)
        mask = mask.to(self.device)
        e_app = self.app_adapter(feats)
        if self.mode == "single":
            return self.classifier(e_app), {"e_app": e_app}
        pooled, weights = self.attn_pool(e_app, mask)
        std = masked_population_std(e_app, mask)
        desc = torch.cat([pooled, std], dim=-1) if self.use_app_consistency else pooled
        aux = {"e_app": e_app, "attn_weights": weights, "mean_app": pooled, "std_app": std}
        return self.classifier(desc), aux

    def forward(self, assets: Sequence[Sequence[np.ndarray]]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Classify assets given as lists of BGR ROI crops (frozen encoder + head)."""
        if len(assets) == 0 or any(len(a) == 0 for a in assets):
            raise ValueError("Every asset needs at least one ROI view")
        flat = self.encode_rois([roi for views in assets for roi in views])
        bags, start = [], 0
        for views in assets:
            bags.append(flat[start:start + len(views)])
            start += len(views)
        feats, mask = pad_bags(bags)
        logits, aux = self.forward_features(feats, mask)
        aux["mask"] = mask
        return logits, aux

    @staticmethod
    def asset_probabilities(logits: torch.Tensor, mask: Optional[torch.Tensor] = None,
                            single_strategy: str = "vote") -> torch.Tensor:
        """Asset-level class probabilities ``[B, C]``.

        Multi-view logits (``[B, C]``) are soft-maxed. Single-frame logits
        (``[B, N, C]``) are fused over valid views by ``"vote"`` (majority
        vote, ties broken by mean probability) or ``"mean"`` probability.
        """
        if logits.dim() == 2:
            return F.softmax(logits, dim=-1)
        probs = F.softmax(logits, dim=-1)
        if mask is None:
            mask = torch.ones(logits.shape[:2], dtype=torch.bool, device=logits.device)
        m = mask.unsqueeze(-1).to(probs.dtype)
        mean = (probs * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        if single_strategy == "mean":
            return mean
        if single_strategy != "vote":
            raise ValueError(f"single_strategy must be 'vote' or 'mean', got '{single_strategy}'")
        votes = F.one_hot(probs.argmax(-1), logits.shape[-1]).to(probs.dtype) * m
        share = votes.sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        blended = share + 1e-4 * mean  # tiny mean-probability term breaks vote ties
        return blended / blended.sum(dim=-1, keepdim=True)

    # -- checkpoint ----------------------------------------------------------
    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """State of adapter / attention / head only (the encoder is re-created from its source)."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items()
                if not k.startswith(_ENCODER_PREFIXES)}

    def load_trainable_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        """Strictly load the trainable parameters; encoder weights in ``state`` are ignored."""
        # legacy checkpoints carry a bias on ``u``; softmax is shift-invariant so it is dropped
        own = {k: v for k, v in state.items()
               if not k.startswith(_ENCODER_PREFIXES) and k != "attn_pool.u.bias"}
        result = self.load_state_dict(own, strict=False)
        missing = [k for k in result.missing_keys if not k.startswith(_ENCODER_PREFIXES)]
        if missing or result.unexpected_keys:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={result.unexpected_keys}")

    def architecture(self) -> Dict[str, Any]:
        """Serializable architecture description stored in checkpoints."""
        return {"backbone": self.cfg.backbone, "num_classes": self.cfg.num_classes,
                "app_dim": self.cfg.app_dim, "use_app_consistency": self.cfg.use_app_consistency,
                "mode": self.cfg.mode, "pooling": self.cfg.pooling, "dropout": self.cfg.dropout,
                "legacy_adapter": self.legacy_adapter, "head_hidden": list(self.head_hidden)}


def _resolve_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA unavailable, using CPU")
        return torch.device("cpu")
    return torch.device(device)


# ---------------------------------------------------------------------------
# Checkpoints (new format + legacy module3 checkpoints)
# ---------------------------------------------------------------------------
def save_checkpoint(model: MultiViewDiagnosisModel, path: str, embed_encoder: bool = False,
                    **extra: Any) -> None:
    """Write trainable weights + architecture (+ ``extra`` metadata such as metrics).

    ``embed_encoder`` additionally stores the frozen encoder weights so the
    checkpoint works offline without downloading pretrained weights (large).
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {"format": CHECKPOINT_FORMAT, "config": model.architecture(),
                               "model_state_dict": model.trainable_state_dict(), **extra}
    if embed_encoder:
        payload["encoder_state_dict"] = {k: v.detach().cpu() for k, v in model.encoder.net.state_dict().items()}
    torch.save(payload, path)


def _embedded_encoder_state(ckpt: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
    """Frozen-encoder weights stored in a checkpoint (new ``encoder_state_dict`` or legacy ``backbone.model.*``)."""
    if "encoder_state_dict" in ckpt:
        return dict(ckpt["encoder_state_dict"])
    prefix = "backbone.model."
    return {k[len(prefix):]: v for k, v in ckpt["model_state_dict"].items() if k.startswith(prefix)}


def _infer_legacy_architecture(ckpt: Mapping[str, Any]) -> Dict[str, Any]:
    """Architecture of a legacy ``module3_train`` checkpoint (``args`` + state_dict shapes)."""
    args = ckpt.get("args", {})
    state = ckpt["model_state_dict"]
    head_keys = sorted(int(k.split(".")[1]) for k in state
                       if k.startswith("classifier.") and k.endswith(".weight"))
    last = state[f"classifier.{head_keys[-1]}.weight"]
    single = bool(args.get("single_frame", False)) or str(args.get("mode", "")).startswith("single")
    return {"backbone": args.get("backbone", "resnet50"), "num_classes": int(last.shape[0]),
            "app_dim": int(state["app_adapter.2.weight" if "app_adapter.2.weight" in state
                                  else "app_adapter.0.weight"].shape[0]),
            "use_app_consistency": not args.get("no_app_consistency", False),
            "mode": "single" if single else "multi", "pooling": args.get("pooling", "attention"),
            "legacy_adapter": "app_adapter.2.weight" in state,
            "head_hidden": [256, 128] if len(head_keys) == 3 else [128]}


def load_checkpoint(path: str, cfg: Optional[DiagnosisConfig] = None, pretrained: bool = True
                    ) -> Tuple[MultiViewDiagnosisModel, Dict[str, Any]]:
    """Build a model from a checkpoint and load its weights.

    The checkpoint's architecture (backbone, mode, pooling, ...) is
    authoritative; ``cfg`` only supplies runtime options (device, dinov3_dir,
    confidence_threshold). Legacy checkpoints are detected from their state dict.

    Returns:
        ``(model_in_eval_mode, checkpoint_dict)``. Encoder weights embedded in the
    checkpoint (``--embed-encoder`` or legacy files) are used instead of downloading.
    """
    resolved = Path(path).expanduser()
    if not resolved.is_file() and not resolved.is_absolute():
        repo_rel = _REPO_ROOT / resolved
        if repo_rel.is_file():
            resolved = repo_rel
    if not resolved.is_file():
        raise FileNotFoundError(f"Diagnosis checkpoint not found: {path}")
    ckpt = torch.load(str(resolved), map_location="cpu", weights_only=False)  # trusted local file
    arch = dict(ckpt["config"]) if "config" in ckpt else _infer_legacy_architecture(ckpt)
    cfg = cfg or DiagnosisConfig()
    arch_fields = ("backbone", "num_classes", "app_dim", "use_app_consistency", "mode", "pooling", "dropout")
    merged = DiagnosisConfig(**{**cfg.__dict__, **{k: arch[k] for k in arch_fields if k in arch}})
    enc_state = _embedded_encoder_state(ckpt)
    model = MultiViewDiagnosisModel(merged, pretrained=pretrained and not enc_state,
                                    legacy_adapter=bool(arch.get("legacy_adapter", False)),
                                    head_hidden=tuple(arch.get("head_hidden", (128,))))
    if enc_state:  # checkpoint carries its own frozen weights: no download needed
        model.encoder.net.load_state_dict(enc_state)
    model.load_trainable_state_dict(ckpt["model_state_dict"])
    return model.eval(), ckpt


# ---------------------------------------------------------------------------
# Predictor used by the pipeline (Thread 4)
# ---------------------------------------------------------------------------
class MultiViewDiagnosisPredictor:
    """Thread-safe asset diagnosis from ROI crops.

    ``predict_rois`` returns ``condition_id`` / ``condition_label`` /
    ``confidence`` / ``probabilities`` (name → prob) / ``num_views`` (the keys
    of ``AssetDiagnosisRecord``) plus ``pred_class`` / ``prediction`` aliases,
    ``uncertain`` and the per-view ``attn_weights``. When
    ``cfg.confidence_threshold > 0`` and the top probability is below it,
    the label is ``"uncertain"`` and ``condition_id`` is ``-1`` (the argmax
    stays in ``pred_class``).
    """

    def __init__(self, cfg: DiagnosisConfig, pretrained: bool = True, allow_untrained: bool = False,
                 model: Optional[MultiViewDiagnosisModel] = None) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        if model is not None:
            self.model = model.eval()
        elif cfg.checkpoint_path:
            self.model, _ = load_checkpoint(cfg.checkpoint_path, cfg, pretrained)
        else:
            default_ckpts = (
                _REPO_ROOT / "weights" / "diagnosis" / "dinov3_best_model.pt",
                _REPO_ROOT / "weights" / "diagnosis" / "best_model.pt",
            )
            auto_ckpt = next((p for p in default_ckpts if p.is_file()), None)
            if auto_ckpt is not None:
                self.model, _ = load_checkpoint(str(auto_ckpt), cfg, pretrained)
            elif allow_untrained:
                logger.warning("Diagnosis predictor has NO trained checkpoint; predictions are random")
                self.model = MultiViewDiagnosisModel(cfg, pretrained=pretrained).eval()
            else:
                raise FileNotFoundError("DiagnosisConfig.checkpoint_path is empty; pass a trained checkpoint "
                                        "(see scripts/train_diagnosis.py) or allow_untrained=True")

    @torch.no_grad()
    def predict_rois(self, roi_images: Sequence[np.ndarray]) -> Dict[str, Any]:
        """Diagnose one asset from its BGR ROI crops (``cv2`` convention)."""
        if len(roi_images) == 0:
            raise ValueError("Empty asset: no ROI views provided")
        with self._lock:
            logits, aux = self.model([list(roi_images)])
            probs = MultiViewDiagnosisModel.asset_probabilities(logits, aux["mask"])[0].cpu()
        pred = int(probs.argmax())
        confidence = float(probs[pred])
        uncertain = self.cfg.confidence_threshold > 0 and confidence < self.cfg.confidence_threshold
        label = UNCERTAIN_LABEL if uncertain else class_name(pred)
        weights = aux.get("attn_weights")
        return {
            "condition_id": -1 if uncertain else pred,
            "condition_label": label,
            "confidence": confidence,
            "probabilities": {class_name(i): float(p) for i, p in enumerate(probs)},
            "num_views": len(roi_images),
            "uncertain": uncertain,
            "pred_class": pred,
            "prediction": label,
            "attn_weights": weights[0, :len(roi_images)].cpu().tolist() if weights is not None else None,
        }


def class_name(idx: int) -> str:
    """Condition name of a class index (falls back to ``str(idx)``)."""
    return CLASS_NAMES[idx] if 0 <= idx < len(CLASS_NAMES) else str(idx)


# ---------------------------------------------------------------------------
# Asset IO shared by train / infer / label scripts
# ---------------------------------------------------------------------------
def _images_in(directory: Path) -> List[str]:
    return sorted(str(p) for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def discover_assets(root: str) -> Dict[str, List[str]]:
    """Find asset ROI folders under ``root``; returns ``uid -> sorted image paths``.

    Any directory named ``asset_*`` that holds images is an asset. The uid is its
    path relative to ``root`` joined by ``_`` with the legacy ``module2_out`` /
    ``assets`` components dropped, e.g. ``30-5/module2_out/assets/asset_000`` →
    ``30-5_asset_000`` (identical to the legacy uid, so old ``labels.json`` files work).
    """
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"Assets root not found: {root}")
    assets: Dict[str, List[str]] = {}
    for dirpath, dirnames, _ in os.walk(base):
        dirnames.sort()
        path = Path(dirpath)
        if not path.name.startswith("asset_"):
            continue
        images = _images_in(path)
        if images:
            parts = [p for p in path.relative_to(base).parts if p not in ("module2_out", "assets")]
            assets["_".join(parts or [path.name])] = images
    return assets


def _manifest_asset_uid(rec: Mapping[str, Any], resolved_paths: Sequence[str]) -> str:
    """Derive a canonical asset UID matching ``discover_assets`` (e.g. ``asset_0000``)."""
    asset_dir = str(rec.get("asset_dir") or "").strip()
    if asset_dir:
        return Path(asset_dir).name
    if resolved_paths:
        parent_name = Path(resolved_paths[0]).parent.name
        if parent_name.startswith("asset_"):
            return parent_name
    raw_id = str(rec["asset_id"])
    return f"asset_{int(raw_id):04d}" if raw_id.isdigit() else raw_id


def load_manifest_assets(manifest: str) -> Dict[str, List[str]]:
    """Read ROI paths from a pipeline record file (JSON list, ``{"assets": [...]}`` or JSONL).

    Each record needs ``asset_id`` and ``roi_paths``; relative paths resolve against the manifest folder.
    UIDs align with :func:`discover_assets` (preferring ``asset_dir`` / parent folder name ``asset_XXXX``).
    """
    path = Path(manifest)
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:  # JSON lines
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    records = data.get("assets", data.get("records", [])) if isinstance(data, dict) else data
    assets: Dict[str, List[str]] = {}
    for rec in records:
        paths = [str(p) if Path(p).is_absolute() else str(path.parent / p) for p in rec.get("roi_paths", [])]
        if paths:
            assets[_manifest_asset_uid(rec, paths)] = paths
    return assets


def load_views(paths: Sequence[str]) -> List[np.ndarray]:
    """Read BGR images, silently skipping unreadable files."""
    images = (cv2.imread(p) for p in paths)
    return [img for img in images if img is not None]


def load_labels(path: str) -> Dict[str, int]:
    """Read ``labels.json`` (``uid -> class id``); ``-1`` entries (non-manhole) are dropped."""
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    return {k: int(v) for k, v in raw.items() if int(v) >= 0}


# ---------------------------------------------------------------------------
# Metrics (paper: accuracy, balanced accuracy, macro F1)
# ---------------------------------------------------------------------------
def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int],
                           num_classes: int = 4) -> Dict[str, Any]:
    """Accuracy, balanced accuracy (mean recall over present classes), macro F1, per-class F1, confusion matrix."""
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    labels = list(range(num_classes))
    present = sorted(set(y_true))
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))) if len(y_true) else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if len(y_true) else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "per_class_f1": {class_name(i): float(v) for i, v in enumerate(per_class)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n": len(y_true),
    }
