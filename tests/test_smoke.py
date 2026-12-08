"""CPU-only shape and loss tests with synthetic inputs; no weight downloads."""
import importlib.util
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exploratory/src"))
from brain_tumor.models import MultiScaleViT, progressive_rank_loss


class ModelSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_exploratory_shapes_and_fusion_ablation(self):
        model = MultiScaleViT(num_classes=4, pretrained=False, gradient_checkpointing=False).eval()
        inputs = torch.zeros(1, 3, 224, 224)
        with torch.inference_mode():
            output = model(inputs)
            self.assertEqual(tuple(output["logits"].shape), (1, 4))
            self.assertEqual([tuple(f.shape) for f in output["features"]], [(1, 128, 3, 3), (1, 128, 7, 7), (1, 128, 14, 14)])
            torch.testing.assert_close(output["logits"], torch.stack(output["head_logits"]).mean(0))
            model.use_fusion = False
            self.assertTrue(torch.isfinite(model(inputs)["logits"]).all())

    def test_original_multiscale_shapes_and_losses(self):
        spec = importlib.util.spec_from_file_location("original_multiscale_test", ROOT / "training_scripts/train_test_brain_cancer_multiscale.py")
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        model = original.MultiScaleViTMIMOUNet(num_classes=4, pretrained=False).eval()
        with torch.inference_mode():
            logits, features, images = model(torch.zeros(1, 3, 224, 224))
        self.assertEqual([tuple(x.shape) for x in logits], [(1, 4)] * 3)
        self.assertEqual([tuple(x.shape[-2:]) for x in images], [(56, 56), (112, 112), (224, 224)])
        self.assertEqual([tuple(x.shape) for x in features], [(1, 256, 3, 3), (1, 256, 7, 7), (1, 256, 14, 14)])
        head_logits = [torch.randn(2, 4, requires_grad=True) for _ in range(3)]
        labels = torch.tensor([0, 1])
        loss = original.MultiScaleViTMIMOUNet.multitask_loss(head_logits, labels)
        torch.testing.assert_close(loss, sum(F.cross_entropy(h, labels) for h in head_logits))
        rank = original.MultiScaleViTMIMOUNet.rank_loss(head_logits, labels)
        self.assertGreaterEqual(rank.item(), 0)
        (loss + rank).backward()
        for logits in head_logits:
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_progressive_ranking_and_gradient(self):
        logits = [torch.randn(3, 4, requires_grad=True) for _ in range(3)]
        loss = progressive_rank_loss(logits, torch.tensor([0, 1, 2]), margin=0.05)
        self.assertGreaterEqual(loss.item(), 0)
        loss.backward()
        for value in logits:
            self.assertTrue(torch.isfinite(value.grad).all())


if __name__ == "__main__":
    unittest.main()
