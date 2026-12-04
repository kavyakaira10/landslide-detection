import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.dataset import augment, make_loader, seed_everything
from src.losses import segmentation_loss
from src.metrics import evaluate, region_counts, select_threshold
from src.preprocessing import CHANNELS, Preprocessor

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_normalization(self):
        with TemporaryDirectory() as tmp:
            stats = Path(tmp) / "stats.json"
            stats.write_text(json.dumps({"fit_split": "train", "channel_order": CHANNELS,
                                        "mean": list(range(14)), "safe_std": [1] + [2] * 13}))
            image = np.broadcast_to(np.arange(14) + 2, (128, 128, 14))
            result = Preprocessor(stats)(image)
            self.assertEqual(result.dtype, np.float32)
            np.testing.assert_array_equal(result[:, 0, 0], [2] + [1] * 13)
            self.assertEqual(Preprocessor(stats, 12)(image).shape, (12, 128, 128))
            with self.assertRaises(ValueError):
                Preprocessor(stats)(np.full(image.shape, np.nan))

    def test_alignment_and_seed(self):
        mask = np.zeros((1, 128, 128), dtype=np.float32)
        mask[:, 3:12, 7:10] = 1
        image = np.repeat(mask, 14, axis=0)
        for seed in range(8):
            seed_everything(seed)
            transformed, labels = augment(image, mask)
            np.testing.assert_equal(transformed, np.repeat(labels, 14, axis=0))
            np.testing.assert_equal(np.unique(labels), [0, 1])
        batches = []
        for _ in range(2):
            seed_everything(42)
            batches.append(next(iter(make_loader(ROOT, "train"))))
        for first, second in zip(*batches):
            torch.testing.assert_close(first, second, atol=0, rtol=0)
        self.assertEqual(batches[0][0].shape, (8, 14, 128, 128))
        self.assertEqual(batches[0][1].shape, (8, 1, 128, 128))
        self.assertEqual(batches[0][1].dtype, torch.float32)

    def test_manifests(self):
        combined = []
        for split, count in zip(("train", "val", "test"), (2659, 570, 570)):
            ids = (ROOT / f"configs/splits/{split}.txt").read_text().split()
            self.assertEqual(len(ids), count)
            combined.extend(ids)
        self.assertEqual(len(set(combined)), len(combined))
        for folder in ("img", "mask"):
            files = (ROOT / "data/TrainData" / folder).glob("*.h5")
            self.assertEqual({p.stem.split("_")[-1] for p in files}, set(combined))
        first, second = (next(iter(make_loader(ROOT, "val"))) for _ in range(2))
        torch.testing.assert_close(first[0], second[0], atol=0, rtol=0)

    def test_matching(self):
        truth = np.zeros((32, 32), dtype=bool)
        truth[0, :13] = 1
        truth[3, :14] = 1
        truth[6:10, :22] = 1
        truth[13:16, :30] = 1
        truth[28, 28] = truth[29, 29] = 1
        totals, hits = region_counts(truth, truth, 0.5)
        np.testing.assert_equal(totals, [2, 2, 1])
        np.testing.assert_equal(totals, hits)
        truth[:] = False
        truth[2, (2, 4)] = 1
        predicted = truth.copy()
        predicted[2, 3] = 1
        np.testing.assert_equal(region_counts(truth, predicted, 0.25)[1], [1, 0, 0])
        np.testing.assert_equal(region_counts(predicted, truth, 0.25)[1], [1, 0, 0])
        self.assertEqual(region_counts(truth, predicted, 0.5)[1].sum(), 0)

    def test_empty_full_and_threshold_ties(self):
        empty = np.zeros((1, 8, 8))
        full = np.ones_like(empty)
        self.assertIsNone(evaluate(empty, empty, 0.5)["f1"])
        self.assertEqual(evaluate(full, empty, 0.5)["empty_alarm_rate"], 1)
        self.assertEqual(evaluate(empty, full, 0.5)["region_iou25_medium_missed"], 1)
        self.assertEqual(select_threshold([{"threshold": t, "f1": 0.5} for t in (0.45, 0.55)])
                         ["threshold"], 0.55)

    def test_losses(self):
        for target_value in (0, 1):
            for variant in ("bce", "bce_dice", "focal"):
                logits = torch.tensor([-20., 0., 20.], requires_grad=True)
                target = torch.full_like(logits, target_value)
                loss = segmentation_loss(logits, target, variant)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(logits.grad).all())
