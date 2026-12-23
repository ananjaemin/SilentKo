"""Check take loading with synthetic clips and a stand-in for the visual encoder."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from collection import PLAN
from lipread import load_model
from personalize import collect
from studio import save_take


class PersonalizeTest(unittest.TestCase):
    def test_collect(self):
        bundle = load_model("cpu")
        clip = np.zeros((120, 96, 96, 3), np.uint8)
        prompts = [p for p in PLAN if p["split"] == "train"]
        with TemporaryDirectory() as tmp, patch("personalize.prefix", return_value=torch.zeros(120, 256)):
            root = Path(tmp)
            for p in prompts[:-1]:
                save_take(root, p, clip, {"quality": {"frames": 120}})
            with self.assertRaisesRegex(ValueError, "1개를 아직"):
                collect(bundle, "cpu", root / "train")
            save_take(root, prompts[-1], clip, {"quality": {"frames": 120}})
            rows = collect(bundle, "cpu", root / "train")
            self.assertEqual({r["text"] for r in rows}, {p["text"] for p in prompts})
            self.assertEqual([r["split"] for r in rows], ["train"] * 60 + ["val"] * 20)
            path = root / "train" / prompts[0]["id"] / "record.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), "text": "다른 문장"}))
            with self.assertRaisesRegex(ValueError, "맞지 않습니다"):
                collect(bundle, "cpu", root / "train")


if __name__ == "__main__":
    unittest.main()
