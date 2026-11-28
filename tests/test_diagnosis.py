"""Unit tests for mv_manhole.diagnosis (MIL attention, population std, rejection, checkpoints)."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn as nn

from mv_manhole.config import DiagnosisConfig
from mv_manhole.diagnosis import (
    BACKBONE_DIMS,
    MultiViewDiagnosisModel,
    MultiViewDiagnosisPredictor,
    load_checkpoint,
    masked_population_std,
    pad_bags,
    save_checkpoint,
)


class _DummyEncoder(nn.Module):
    """Lightweight deterministic encoder replacing DINOv3/ResNet50 in fast unit tests."""

    def __init__(self, out_dim: int = 768) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.proj = nn.Linear(3, out_dim, bias=False)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Mean RGB color per image [B, 3] -> [B, out_dim]
        rgb_mean = images.mean(dim=(2, 3))
        return self.proj(rgb_mean)


class TestPopulationStdAndPadding(unittest.TestCase):
    def test_masked_population_std_matches_unbiased_false(self):
        x = torch.tensor([
            [[1.0, 2.0], [3.0, 6.0], [99.0, 99.0]],  # 2 valid views + 1 padded view
            [[5.0, 7.0], [88.0, 88.0], [77.0, 77.0]],  # 1 valid view + 2 padded views
        ])
        mask = torch.tensor([
            [True, True, False],
            [True, False, False],
        ])
        std = masked_population_std(x, mask, eps=0.0)
        # First item: population std of [1, 3] = 1.0, [2, 6] = 2.0 (NOT sample std sqrt(2), sqrt(8)!)
        self.assertTrue(torch.allclose(std[0], torch.tensor([1.0, 2.0]), atol=1e-5))
        # Second item: single valid view -> strictly zero vector
        self.assertTrue(torch.allclose(std[1], torch.tensor([0.0, 0.0]), atol=1e-6))

    def test_pad_bags(self):
        b1 = torch.ones((2, 4))
        b2 = torch.ones((4, 4)) * 2.0
        feats, mask = pad_bags([b1, b2])
        self.assertEqual(tuple(feats.shape), (2, 4, 4))
        self.assertEqual(mask[0].tolist(), [True, True, False, False])
        self.assertEqual(mask[1].tolist(), [True, True, True, True])


class TestMultiViewDiagnosisModel(unittest.TestCase):
    def test_all_six_backbone_dims_registered(self):
        self.assertEqual(
            set(BACKBONE_DIMS.keys()),
            {"dinov3", "resnet50", "efficientnet_b0", "swin_t", "convnext_t", "vit_b_16"},
        )

    def test_forward_multi_and_single_and_no_consistency(self):
        rois_a = [np.full((64, 64, 3), 50, dtype=np.uint8), np.full((64, 64, 3), 150, dtype=np.uint8)]
        rois_b = [np.full((64, 64, 3), 200, dtype=np.uint8)]

        for mode, use_cons, expected_head_in in [
            ("multi", True, 512),
            ("multi", False, 256),
            ("single", True, 256),
        ]:
            cfg = DiagnosisConfig(
                backbone="dinov3",
                num_classes=4,
                app_dim=256,
                use_app_consistency=use_cons,
                mode=mode,
                device="cpu",
            )
            model = MultiViewDiagnosisModel(cfg, pretrained=False, encoder=_DummyEncoder(768))
            self.assertEqual(model.classifier[0].in_features, expected_head_in)
            logits, aux = model([rois_a, rois_b])
            if mode == "multi":
                self.assertEqual(tuple(logits.shape), (2, 4))
                self.assertTrue(torch.allclose(aux["attn_weights"][0].sum(), torch.tensor(1.0), atol=1e-5))
                self.assertEqual(aux["attn_weights"][1, 1].item(), 0.0)
                self.assertTrue(torch.allclose(aux["std_app"][1], torch.zeros(256), atol=1e-6))
            else:
                self.assertEqual(tuple(logits.shape), (2, 2, 4))

    def test_confidence_rejection_and_checkpoint_roundtrip(self):
        cfg = DiagnosisConfig(
            backbone="dinov3",
            num_classes=4,
            app_dim=256,
            use_app_consistency=True,
            mode="multi",
            device="cpu",
            confidence_threshold=0.9999,
        )
        model = MultiViewDiagnosisModel(cfg, pretrained=False, encoder=_DummyEncoder(768))
        predictor = MultiViewDiagnosisPredictor(cfg, model=model)
        rois = [np.zeros((64, 64, 3), dtype=np.uint8), np.full((64, 64, 3), 128, dtype=np.uint8)]
        out = predictor.predict_rois(rois)
        self.assertTrue(out["uncertain"])
        self.assertEqual(out["condition_id"], -1)
        self.assertEqual(out["condition_label"], "uncertain")
        self.assertEqual(out["num_views"], 2)

        with TemporaryDirectory() as tmp:
            ckpt_path = str(Path(tmp) / "ckpt.pt")
            save_checkpoint(model, ckpt_path, epoch=5)
            # Load state_dict into another model with DummyEncoder via torch.load
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["config"]["backbone"], "dinov3")
            reloaded = MultiViewDiagnosisModel(cfg, pretrained=False, encoder=_DummyEncoder(768))
            reloaded.load_trainable_state_dict(ckpt["model_state_dict"])
            for p1, p2 in zip(model.classifier.parameters(), reloaded.classifier.parameters()):
                self.assertTrue(torch.allclose(p1, p2))


if __name__ == "__main__":
    unittest.main()
