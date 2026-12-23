"""Single-speaker fitting checks with artificial features and prompts."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from lipread import load_model
import lora_model
from multi_train import install_head
from personal_fit import _partition, _validate, fit


class PersonalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.bundle = load_model("cpu")
        rng = torch.Generator().manual_seed(123)
        cls.rows = [dict(x=torch.randn(12+i%2, 256, generator=rng), text="가"+chr(44032+i),
                         speaker="private-speaker", session=f"private-{i}",
                         split="train" if i<60 else "val") for i in range(80)]

    def test_partition(self):
        train, val = _partition(self.rows, self.bundle[1])
        self.assertEqual([r["text"] for r in train+val], [r["text"] for r in self.rows])
        for change in (dict(split="test"), dict(speaker="other"), dict(text="가 가")):
            with self.assertRaises(ValueError):
                _partition(self.rows[:-1] + [dict(self.rows[-1], **change)], self.bundle[1])

    @patch("personal_fit.EPOCHS", 2)
    def test_checkpoints(self):
        before = [(p, p._version, p.requires_grad) for p in self.bundle[0].parameters()]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            m = fit(self.rows, self.bundle, out, "cpu")
            self.assertTrue(all(p._version == version and p.requires_grad == grad
                                for p, version, grad in before))
            raw = (out/"metrics.json").read_text()
            self.assertEqual(json.loads(raw), m)
            self.assertNotIn("private", raw)
            self.assertNotIn("가", raw)
            self.assertFalse(m["refit_evaluated"])
            self.assertEqual(set(m["runs"]), {"10", "30", "60"})
            _, val = _partition(self.rows, self.bundle[1])
            for method in ("linear", "lora"):
                record = m["runs"]["60"][method]
                self.assertEqual(m["refit_epochs"][method], min(record["history"],
                    key=lambda e: (e["val_cer"],e["val_loss"]))["epoch"])
                bundle = deepcopy(self.bundle)
                loader = install_head if method == "linear" else lora_model.load
                loader(bundle, out/f"{method}.pt")
                score = _validate(bundle, bundle[0].decoder.ctcdecoder.fc, val, "cpu")
                self.assertEqual(score, {k: record[k] for k in score})
                loader(bundle, out/f"{method}80.pt")
