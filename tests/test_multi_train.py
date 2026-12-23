"""Synthetic, CPU-only checks for multi-speaker head comparison."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from lipread import VOCAB
from multi_train import TemporalHead, _evaluate, _parts, install_head, train


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        with VOCAB.open(encoding="utf-8-sig") as f:
            self.vocab = {int(r["id"]): r["char"] for r in csv.DictReader(f)}
        torch.manual_seed(42)
        self.fc = torch.nn.Linear(256, len(self.vocab))
        self.decoder = SimpleNamespace(fc=self.fc)
        self.bundle = SimpleNamespace(decoder=SimpleNamespace(ctcdecoder=self.decoder)), self.vocab, {}
        with torch.inference_mode():
            self.rows = [dict(speaker=f"private-{i}", session=f"recording-{i}",
                              x=torch.randn(12+i, 256), text=word, split=("train", "val", "test")[i//2])
                         for i, word in enumerate(["감자", "고구마", "양파", "사과", "자두", "아침"])]

    def test_temporal_identity_and_padding(self):
        head = TemporalHead(self.fc).eval()
        x = torch.randn(1, 10, 256)
        self.assertTrue(torch.equal(head(x), self.fc(x)))
        torch.nn.init.normal_(head.up[-1].weight, std=0.1)
        padded = torch.nn.functional.pad(x, (0, 0, 0, 4))
        torch.testing.assert_close(head(x), head(padded)[:, :10])

    def test_disjoint(self):
        for extra in (dict(speaker="private-0"), dict(text="감 자"), dict(split="unknown")):
            with self.assertRaises(ValueError):
                _parts(self.rows + [dict(self.rows[-1], **extra)], self.vocab)
        with self.assertRaises(ValueError):
            _parts(self.rows[:4], self.vocab)

    def test_training_and_reload(self):
        original = self.fc.weight.detach().clone()
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = train(self.rows, self.bundle, out)
            self.assertIs(self.decoder.fc, self.fc)
            self.assertTrue(torch.equal(self.fc.weight, original))
            raw = (out / "metrics.json").read_text()
            self.assertEqual(json.loads(raw), report)
            for private in ("private-", "recording-", "감자", "자두"):
                self.assertNotIn(private, raw)
            self.assertEqual(report["winner"], min(report["val"], key=lambda name: (
                report["val"][name]["cer"], report["val"][name]["loss"])))
            test = _parts(self.rows, self.vocab)["test"]
            for name in ("temporal", "linear"):
                path = out / f"{name}.pt"
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                install_head(self.bundle, path)
                self.assertFalse(self.decoder.fc.training)
                score = _evaluate(self.decoder.fc, test, self.vocab)
                self.assertEqual(score, report["test"][name])
                self.assertEqual(len(score["by_speaker"]), 2)
            state = self.decoder.fc.state_dict()
            state["weight"] = torch.full_like(state["weight"], float("nan"))
            torch.save(state, out / "bad.pt")
            with self.assertRaises(ValueError):
                install_head(self.bundle, out / "bad.pt")
