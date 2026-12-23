"""Single-speaker learning curves from frozen pre-block visual features.

The caller supplies seeded row order. Only the 20 held-out prompts are scored.
Files with '80' in their name use every prompt and have no validation score.
"""
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import tempfile

import torch

import lora_model
from lora_fit import BATCH, _batches, _features, _loss
from multi_train import _rank
from train_head import BLANK, EPOCHS, LR, SEED, _prepare, _score

SIZES = (10, 30, 60)
METHODS = ("linear", "lora")


def _partition(rows, vocab):
    if Counter(r["split"] for r in rows) != {"train": 60, "val": 20}:
        raise ValueError("Expected 60 training and 20 validation rows only")
    if len({r["speaker"] for r in rows}) != 1 or not rows[0]["speaker"]:
        raise ValueError("Expected one speaker")
    valid, rejected = _prepare(rows, vocab)
    if rejected:
        raise ValueError(f"Ineligible personal rows: {dict(rejected)}")
    if len({r["text"].replace(" ", "") for r in valid}) != len(valid):
        raise ValueError("Repeated personal prompt")
    return ([r for r in valid if r["split"] == "train"],
            [r for r in valid if r["split"] == "val"])


@torch.no_grad()
def _validate(bundle, head, rows, device):
    encoded = []
    for batch in _batches(rows):
        activations, lengths = _features(bundle, batch, device)
        for r, x, n in zip(batch, activations.cpu(), lengths.tolist()):
            encoded.append(dict(r, x=x[:n]))
    return _score(deepcopy(head).cpu().eval(), encoded, bundle[1])


def _save(method, bundle, head, path):
    if method == "lora":
        lora_model.save(bundle, path)
    else:
        state = {k: v.cpu() for k, v in head.state_dict().items()}
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise ValueError("Non-finite linear head")
        torch.save(state, path)


def _run(method, base, train, val, epochs, device, path):
    # Each condition starts from the same weights, adapter init and shuffle seed.
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = deepcopy(base[0]).eval().requires_grad_(False)
    bundle = (model, base[1], base[2])
    head = model.decoder.ctcdecoder.fc.to(device)
    if method == "lora":
        params = lora_model.wrap(bundle)
    else:
        params = list(head.requires_grad_(True).parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.01)
    best, history = None, []
    for epoch in range(1, epochs + 1):
        total = 0.
        for batch in _batches(train, rng):
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(bundle, batch, head, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(batch)
        if val is None:
            continue
        score = _validate(bundle, head, val, device)
        history.append(dict(epoch=epoch, train_step_loss=total/len(train),
                            val_cer=score["cer"], val_loss=score["loss"]))
        if best is None or _rank(score) < _rank(best):
            best = dict(score, best_epoch=epoch)
            if path:
                _save(method, bundle, head, path)
    if val is None:
        _save(method, bundle, head, path)
        return None
    print(f"{method} n={len(train)} epoch={best['best_epoch']} val CER={best['cer']:.4f}",
          flush=True)
    return dict(best, history=history)


def fit(rows, bundle, outdir, device):
    """Compare independently reinitialized alternatives, then refit each on 80."""
    train, val = _partition(rows, bundle[1])
    if bundle[0].training:
        raise ValueError("Expected an eval-mode original model")
    base = _validate(bundle, bundle[0].decoder.ctcdecoder.fc, val, device)
    out = Path(outdir)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        runs = {}
        for n in SIZES:
            runs[str(n)] = {}
            for method in METHODS:
                path = stage / f"{method}.pt" if n == len(train) else None
                runs[str(n)][method] = _run(method, bundle, train[:n], val, EPOCHS, device, path)
        candidates = {"base": base, **runs["60"]}
        winner = min(candidates, key=lambda name: _rank(candidates[name]))
        refit_epochs = {m: runs["60"][m]["best_epoch"] for m in METHODS}
        for m in METHODS:
            _run(m, bundle, train + val, None, refit_epochs[m], device, stage / f"{m}80.pt")
        metrics = dict(base=base, runs=runs, winner=winner, refit_epochs=refit_epochs,
                       counts=dict(train=len(train), val=len(val), refit=len(train)+len(val)),
                       refit_evaluated=False, device=str(device), seed=SEED, batch_size=BATCH,
                       epochs=EPOCHS, lr=LR, decoder="greedy_ctc", blank=BLANK,
                       selection=["val_cer", "val_loss"])
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)
                                            + "\n", encoding="utf-8")
        for name in ("linear.pt", "lora.pt", "linear80.pt", "lora80.pt", "metrics.json"):
            os.chmod(stage / name, 0o600)
            os.replace(stage / name, out / name)
    return metrics
