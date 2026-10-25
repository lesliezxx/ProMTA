import unittest

import torch

from trainers.anchor_weight import (
    BoundedAnchorWeight,
    anchor_weight_at_epoch,
    ratio_anchor_target,
)


class AnchorWeightTests(unittest.TestCase):
    def test_ratio_targets(self):
        expected = {10: 0.5, 25: 0.2, 50: 0.1, 100: 0.05}
        for percentage, target in expected.items():
            self.assertAlmostEqual(ratio_anchor_target(percentage), target)

    def test_ratio_fixed_schedule(self):
        self.assertAlmostEqual(
            anchor_weight_at_epoch("ratio_fixed", 100, 50, 100), 0.05
        )

    def test_cosine_schedule_starts_and_ends_at_expected_weights(self):
        self.assertAlmostEqual(
            anchor_weight_at_epoch("ratio_cosine", 100, 0, 100), 0.5
        )
        self.assertAlmostEqual(
            anchor_weight_at_epoch("ratio_cosine", 100, 9, 100), 0.5
        )
        self.assertAlmostEqual(
            anchor_weight_at_epoch("ratio_cosine", 100, 99, 100), 0.05
        )

    def test_ten_percent_cosine_schedule_remains_half(self):
        for epoch in (0, 9, 50, 99):
            self.assertAlmostEqual(
                anchor_weight_at_epoch("ratio_cosine", 10, epoch, 100), 0.5
            )

    def test_bounded_learnable_correction_has_gradient_and_bounds(self):
        controller = BoundedAnchorWeight(
            0.2,
            learnable=True,
            max_relative_delta=0.5,
            regularization_weight=0.01,
        )
        self.assertAlmostEqual(float(controller()), 0.2)
        controller().backward()
        self.assertIsNotNone(controller.adjustment.grad)
        with torch.no_grad():
            controller.adjustment.fill_(100.0)
        self.assertLessEqual(float(controller()), 0.3 + 1e-6)
        with torch.no_grad():
            controller.adjustment.fill_(-100.0)
        self.assertGreaterEqual(float(controller()), 0.1 - 1e-6)

    def test_nonlearnable_controller_adds_no_checkpoint_keys(self):
        controller = BoundedAnchorWeight(0.5, learnable=False)
        self.assertEqual(controller.state_dict(), {})


if __name__ == "__main__":
    unittest.main()
