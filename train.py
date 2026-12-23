"""Train a head or visual LoRA on your own labeled mouth crops."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import lora_fit
import lora_model
import multi_train
from lipread import encode_clip, load_model
from train_head import _prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--method", choices=["heads", "lora"], default="heads")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    os.umask(0o077)
    if args.out.exists():
        parser.error("Choose a new output directory.")
    torch.set_num_threads(2)
    bundle = load_model(args.device)
    rows = []
    seen = set()
    with args.manifest.open(encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            path = (args.manifest.parent / entry["clip"]).resolve()
            if path in seen or not path.is_relative_to(args.manifest.parent.resolve()):
                raise ValueError("Repeated clip or path outside the manifest directory")
            seen.add(path)
            rgb = np.load(path, allow_pickle=False)
            x = (lora_model.prefix(bundle, rgb, args.device) if args.method == "lora"
                 else encode_clip(rgb, bundle, args.device)[0].clone())
            rows.append(dict(x=x, text=entry["text"], speaker=entry["speaker"],
                             session=entry["session"], split=entry["split"]))
    rows, rejected = _prepare(rows, bundle[1])
    if rejected:
        raise ValueError(dict(rejected))
    if args.method == "lora":
        metrics = lora_fit.fit(rows, bundle, args.out, args.device)
    else:
        metrics = multi_train.train(rows, bundle, args.out)
    print(json.dumps({"counts": metrics["counts"], "winner": metrics["winner"]}))


if __name__ == "__main__":
    main()
