"""Synthetic features and the frozen OLKAVS checkpoint."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from lipread import load_model
from lora_fit import _loss, _score, fit
from multi_train import _parts


class LoRAFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.bundle = load_model("cpu")
        generator = torch.Generator().manual_seed(333)
        cls.rows = [dict(x=torch.randn(14 + i, 256, generator=generator),
                         text=word, session=f"session-{i}", speaker=f"speaker-{i}",
                         split=("train", "val", "test")[i // 2])
                    for i, word in enumerate(["과자", "감자", "사과", "오이", "후추", "소금"])]

    def test_unequal_lengths(self):
        rows = _parts(self.rows, self.bundle[1])["train"]
        head = self.bundle[0].decoder.ctcdecoder.fc
        with torch.no_grad():
            batched = _loss(self.bundle, rows, head, "cpu")
            independent = torch.stack([_loss(self.bundle, [r], head, "cpu") for r in rows])
            torch.testing.assert_close(batched, independent.mean(), rtol=1e-5, atol=1e-5)

    def test_fit(self):
        model, vocab, _ = self.bundle
        parts = _parts(self.rows, vocab)
        baseline = _score(self.bundle, parts["test"], "cpu")
        fixed = [(p, p._version) for p in model.parameters()]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            metrics = fit(self.rows, self.bundle, out, "cpu")
            self.assertEqual(len(metrics["history"]), 3)
            self.assertEqual(metrics["parameters"], 8192)
            self.assertEqual(metrics["counts"], dict(train=2, val=2, test=2))
            self.assertEqual(metrics["test"]["base"], baseline)
            self.assertEqual(metrics["test"]["lora"], _score(self.bundle, parts["test"], "cpu"))
            self.assertEqual(metrics["best_epoch"], min(metrics["history"],
                key=lambda h: (h["val_cer"], h["val_loss"]))["epoch"])
            self.assertTrue(metrics["reload_verified"])
            self.assertTrue(all(p._version == v and not p.requires_grad for p, v in fixed))
            self.assertEqual({f.name for f in out.iterdir()}, {"metrics.json", "adapter.pt"})
            checkpoint = torch.load(out / "adapter.pt", weights_only=True)
            self.assertEqual(sum(p.numel() for p in checkpoint.values()), 8192)
            raw = (out / "metrics.json").read_text(encoding="utf-8")
            self.assertEqual(json.loads(raw), metrics)
            for identifier in ["speaker-", "session-", "과자", "후추"]:
                self.assertNotIn(identifier, raw)
