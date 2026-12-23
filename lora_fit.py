"""Train only the final visual attention adapters on cached pre-block features."""
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import tempfile

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import lora_model
from multi_train import _evaluate, _parts, _rank
from train_head import BLANK, LR, SEED

BATCH = 8
EPOCHS = 3


def _batches(rows, rng=None):
    # Similar lengths group identical sequences for the exact-length suffix.
    ordered = list(rows)
    if rng is not None:
        rng.shuffle(ordered)
    ordered.sort(key=lambda r: len(r["x"]))
    batches = [ordered[i:i + BATCH] for i in range(0, len(ordered), BATCH)]
    if rng is not None:
        rng.shuffle(batches)
    return batches


def _features(bundle, batch, device):
    lengths = torch.tensor([len(r["x"]) for r in batch], dtype=torch.long)
    padded = pad_sequence([r["x"] for r in batch], batch_first=True)
    return lora_model.suffix(bundle, padded.to(device), lengths), lengths


def _loss(bundle, batch, head, device):
    features, lengths = _features(bundle, batch, device)
    logits = head(features)
    labels = torch.cat([r["target"] for r in batch]).to(device)
    target_lengths = torch.tensor([len(r["target"]) for r in batch])
    loss = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), labels, lengths,
                      target_lengths, blank=BLANK)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite LoRA CTC loss")
    return loss


@torch.no_grad()
def _score(bundle, rows, device):
    # Reuse the CPU decoder and the exact same CER implementation as the head study.
    features = []
    for batch in _batches(rows):
        activations, lengths = _features(bundle, batch, device)
        for row, x, n in zip(batch, activations.cpu(), lengths.tolist()):
            features.append(dict(row, x=x[:n]))
    return _evaluate(bundle[0].decoder.ctcdecoder.fc, features, bundle[1])


def fit(rows, bundle, outdir, device):
    """Wrap a fresh model, freeze the CTC head, leave the best trained adapter loaded."""
    parts = _parts(rows, bundle[1])
    model = bundle[0]
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    params = list(lora_model.wrap(bundle))
    # Eval mode keeps the frozen Conformer dropout and batch norm unchanged.
    model.eval()
    if not params or {id(p) for p in model.parameters() if p.requires_grad} != {id(p) for p in params}:
        raise ValueError("Expected only LoRA parameters to be trainable")
    head = deepcopy(model.decoder.ctcdecoder.fc).requires_grad_(False).to(device)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.01)
    initial = [p.detach().clone() for p in params]
    val = {"base": _score(bundle, parts["val"], device)}
    history = []
    outdir = Path(outdir)
    outdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        path = Path(tmp) / "adapter.pt"
        for epoch in range(1, EPOCHS + 1):
            total = 0.
            for batch in _batches(parts["train"], rng):
                optimizer.zero_grad(set_to_none=True)
                loss = _loss(bundle, batch, head, device)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                total += len(batch) * loss.item()
            score = _score(bundle, parts["val"], device)
            history.append(dict(epoch=epoch, train_step_loss=total / len(parts["train"]),
                                val_cer=score["cer"], val_loss=score["loss"]))
            print(f"LoRA epoch {epoch} val CER {score['cer']:.4f}", flush=True)
            if "lora" not in val or _rank(score) < _rank(val["lora"]):
                val["lora"] = score
                best_epoch = epoch
                best = [p.detach().clone() for p in params]
                lora_model.save(bundle, path)

        winner = min(val, key=lambda name: _rank(val[name]))
        if all(torch.equal(a, b) for a, b in zip(initial, best)):
            raise RuntimeError("LoRA parameters did not change")
        # Only now expose the test set, first to the base, then the reloaded adapter.
        with torch.no_grad():
            for p, original in zip(params, initial):
                p.copy_(original)
        test = {"base": _score(bundle, parts["test"], device)}
        lora_model.load(bundle, path)
        if not all(torch.equal(p, expected) for p, expected in zip(params, best)):
            raise RuntimeError("LoRA checkpoint did not round-trip")
        test["lora"] = _score(bundle, parts["test"], device)
        metrics = dict(
            counts={k: len(v) for k, v in parts.items()},
            groups={k: len({r["speaker"] for r in v}) for k, v in parts.items()},
            parameters=sum(p.numel() for p in params), decoder="greedy_ctc", blank=BLANK,
            seed=SEED, batch_size=BATCH, epochs=EPOCHS, lr=LR, device=str(device),
            selection=["val_cer", "val_loss"], winner=winner, best_epoch=best_epoch,
            history=history, val=val, test=test, reload_verified=True)
        report = Path(tmp) / "metrics.json"
        report.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for item in (path, report):
            os.chmod(item, 0o600)
            os.replace(item, outdir / item.name)
    return metrics
