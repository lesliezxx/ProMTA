import unittest
import importlib.util
from pathlib import Path

import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "trainers" / "foreground_alignment.py"
SPEC = importlib.util.spec_from_file_location("foreground_alignment", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
foreground_alignment_loss = MODULE.foreground_alignment_loss
masked_foreground_features = MODULE.masked_foreground_features
masked_background_features = MODULE.masked_background_features
EMAForegroundPrototypeBank = MODULE.EMAForegroundPrototypeBank


class ForegroundAlignmentLossTests(unittest.TestCase):
    def test_matching_foreground_and_text_have_zero_loss(self):
        patches = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]])
        text = torch.tensor([[1.0, 0.0]], requires_grad=True)
        mask = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        loss = foreground_alignment_loss(patches, text, mask, (2, 2))
        self.assertAlmostEqual(float(loss), 0.0, places=6)

    def test_visual_target_is_detached_but_text_receives_gradient(self):
        patches = torch.randn(2, 4, 3, requires_grad=True)
        text = torch.randn(2, 3, requires_grad=True)
        mask = torch.ones(2, 1, 8, 8)
        loss = foreground_alignment_loss(
            patches, text, mask, (2, 2), stop_gradient_visual=True
        )
        loss.backward()
        self.assertIsNone(patches.grad)
        self.assertIsNotNone(text.grad)
        self.assertTrue(torch.isfinite(text.grad).all())

    def test_empty_masks_return_finite_zero(self):
        patches = torch.randn(2, 4, 3, requires_grad=True)
        text = torch.randn(2, 3, requires_grad=True)
        mask = torch.zeros(2, 1, 8, 8)
        loss = foreground_alignment_loss(patches, text, mask, (2, 2))
        self.assertEqual(float(loss), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_bad_patch_grid_is_rejected(self):
        with self.assertRaises(ValueError):
            foreground_alignment_loss(
                torch.randn(1, 4, 3),
                torch.randn(1, 3),
                torch.ones(1, 1, 8, 8),
                (3, 3),
            )

    def test_masked_pooling_uses_fractional_patch_occupancy(self):
        patches = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
        mask = torch.tensor([[[1.0, 0.5]]])
        features, valid = masked_foreground_features(patches, mask, (1, 2))
        self.assertTrue(bool(valid[0]))
        self.assertTrue(torch.allclose(features, torch.tensor([[4.0 / 3.0, 2.0 / 3.0]])))

    def test_ema_bank_initializes_then_applies_momentum(self):
        bank = EMAForegroundPrototypeBank(1, 2, 2, momentum=0.5)
        valid = torch.tensor([True])
        bank.update_visual(0, torch.tensor([[2.0, 0.0]]), valid)
        self.assertTrue(torch.equal(bank.visual_prototypes[0], torch.tensor([2.0, 0.0])))
        bank.update_visual(0, torch.tensor([[0.0, 2.0]]), valid)
        self.assertTrue(torch.equal(bank.visual_prototypes[0], torch.tensor([1.0, 1.0])))

    def test_empty_foreground_does_not_initialize_ema(self):
        bank = EMAForegroundPrototypeBank(1, 2, 2)
        bank.update_alignment(torch.tensor([[1.0, 0.0]]), torch.tensor([False]))
        self.assertFalse(bool(bank.alignment_initialized))

    def test_zero_gate_makes_visual_injection_identity(self):
        bank = EMAForegroundPrototypeBank(1, 2, 2, gate_init=0.0)
        bank.update_visual(0, torch.tensor([[1.0, 0.0]]), torch.tensor([True]))
        tokens = torch.randn(2, 5, 2)
        injected = bank.inject_visual(tokens, 0, strength=1.0)
        self.assertTrue(torch.equal(tokens, injected))
        self.assertTrue(torch.equal(tokens[:, 0], injected[:, 0]))

    def test_alignment_prototype_changes_the_target(self):
        patches = torch.tensor([[[1.0, 0.0]]])
        text = torch.tensor([[0.0, 1.0]])
        mask = torch.ones(1, 1, 1)
        without_prototype = foreground_alignment_loss(patches, text, mask, (1, 1))
        with_prototype = foreground_alignment_loss(
            patches,
            text,
            mask,
            (1, 1),
            prototype=torch.tensor([0.0, 1.0]),
            prototype_blend=1.0,
        )
        self.assertGreater(float(without_prototype), float(with_prototype))
        self.assertAlmostEqual(float(with_prototype), 0.0, places=6)

    def test_background_pool_uses_complement_mask(self):
        patches = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
        mask = torch.tensor([[[1.0, 0.0]]])
        features, valid = masked_background_features(patches, mask, (1, 2))
        self.assertTrue(bool(valid[0]))
        self.assertTrue(torch.equal(features, torch.tensor([[0.0, 2.0]])))

    def test_semantic_anchor_penalizes_text_drift(self):
        patches = torch.tensor([[[1.0, 0.0]]])
        text = torch.tensor([[1.0, 0.0]])
        anchor = torch.tensor([[0.0, 1.0]])
        mask = torch.ones(1, 1, 1)
        base = foreground_alignment_loss(patches, text, mask, (1, 1))
        anchored = foreground_alignment_loss(
            patches,
            text,
            mask,
            (1, 1),
            text_anchor_features=anchor,
            anchor_weight=0.5,
        )
        self.assertAlmostEqual(float(anchored - base), 0.5, places=6)

    def test_tensor_anchor_weight_receives_gradient(self):
        patches = torch.tensor([[[1.0, 0.0]]])
        text = torch.tensor([[1.0, 0.0]], requires_grad=True)
        anchor = torch.tensor([[0.0, 1.0]])
        weight = torch.tensor(0.5, requires_grad=True)
        mask = torch.ones(1, 1, 1)
        loss = foreground_alignment_loss(
            patches,
            text,
            mask,
            (1, 1),
            text_anchor_features=anchor,
            anchor_weight=weight,
        )
        loss.backward()
        self.assertIsNotNone(weight.grad)
        self.assertAlmostEqual(float(weight.grad), 1.0, places=6)

    def test_margin_ranking_penalizes_background_preference(self):
        patches = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        text = torch.tensor([[0.0, 1.0]])
        mask = torch.tensor([[[1.0, 0.0]]])
        base = foreground_alignment_loss(patches, text, mask, (1, 2))
        ranked = foreground_alignment_loss(
            patches,
            text,
            mask,
            (1, 2),
            rank_weight=0.5,
            rank_margin=0.1,
        )
        self.assertAlmostEqual(float(ranked - base), 0.55, places=6)


if __name__ == "__main__":
    unittest.main()
