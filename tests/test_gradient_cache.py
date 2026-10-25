import importlib.util
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F


MODULE_PATH = Path(__file__).resolve().parents[1] / "trainers" / "gradient_cache.py"
SPEC = importlib.util.spec_from_file_location("gradient_cache", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
cached_loss = MODULE.cached_soft_contrastive_loss


def original_loss(patch, text, temperature):
    image_logits = (patch @ text.T) / temperature
    text_logits = (text @ patch.T) / temperature
    with torch.no_grad():
        similarity = (text @ text.T) / temperature
        targets = F.softmax(similarity / similarity.norm(dim=-1, keepdim=True), dim=-1)
    i2t = -(targets * F.log_softmax(image_logits, dim=-1)).sum(-1).mean()
    t2i = -(targets.T * F.log_softmax(text_logits, dim=-1)).sum(-1).mean()
    return (i2t + t2i) / 2


class GradientCacheTests(unittest.TestCase):
    def test_microbatch_gradient_sum_matches_full_batch(self):
        torch.manual_seed(7)
        temperature = 0.2
        full_patch = torch.randn(6, 5, requires_grad=True)
        full_text = torch.randn(6, 5, requires_grad=True)
        original_loss(full_patch, full_text, temperature).backward()
        expected_patch_grad = full_patch.grad.clone()
        expected_text_grad = full_text.grad.clone()

        patch_bank = full_patch.detach()
        text_bank = full_text.detach()
        actual_patch_grads = []
        actual_text_grads = []
        for start in range(0, 6, 2):
            patch = patch_bank[start:start + 2].clone().requires_grad_()
            text = text_bank[start:start + 2].clone().requires_grad_()
            cached_loss(patch, text, patch_bank, text_bank, start, temperature).backward()
            actual_patch_grads.append(patch.grad)
            actual_text_grads.append(text.grad)

        self.assertTrue(torch.allclose(torch.cat(actual_patch_grads), expected_patch_grad, atol=1e-6))
        self.assertTrue(torch.allclose(torch.cat(actual_text_grads), expected_text_grad, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
