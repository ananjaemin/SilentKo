"""Compare three greedy CTC heads on fixed, speaker-disjoint OLKAVS splits.

train(rows, bundle, outdir) takes dictionaries with x (CPU float32 [T,256]),
text, speaker, session and split (train, val or test). It returns metrics and
writes metrics.json, linear.pt and temporal.pt. The input bundle is unchanged.
For inference call install_head(bundle, path) on a fresh lipread.load_model
bundle for either trained head. For winner == "base", use the original bundle.
"""
from collections import defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import tempfile

import torch
from torch import nn

from train_head import BATCH, BLANK, LR, SEED, _prepare, _score, _step

EPOCHS = 5
PATIENCE = 2


class TemporalHead(nn.Module):
    """The zero-initialized residual starts at the pretrained CTC prediction."""

    def __init__(self, fc):
        super().__init__()
        self.fc = fc
        # No bias before the convolution, so padded frames remain zero.
        self.down = nn.Sequential(nn.LayerNorm(256, elementwise_affine=False),
                                  nn.Linear(256, 32, bias=False), nn.GELU())
        self.conv = nn.Conv1d(32, 32, kernel_size=5, padding=2, bias=False)
        self.up = nn.Sequential(nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 256, bias=False))
        nn.init.zeros_(self.up[-1].weight)

    def forward(self, x):
        h = self.conv(self.down(x).transpose(-1, -2)).transpose(-1, -2)
        return self.fc(x + self.up(h))


def install_head(bundle, path):
    """Replace only the in-memory CPU decoder projection after validating it."""
    model, vocab, _ = bundle
    state = torch.load(path, map_location="cpu", weights_only=True)
    head = nn.Linear(256, len(vocab))
    if "fc.weight" in state:
        head = TemporalHead(head)
    expected = head.state_dict()
    if set(state) != set(expected) or any(
        not isinstance(state[k], torch.Tensor) or state[k].shape != v.shape
        or state[k].dtype != v.dtype or not torch.isfinite(state[k]).all()
        for k, v in expected.items()
    ):
        raise ValueError("Incompatible or non-finite CTC head")
    head.load_state_dict(state, strict=True)
    model.decoder.ctcdecoder.fc = head.eval()


def _parts(rows, vocab):
    valid, rejected = _prepare(rows, vocab)
    if rejected:
        raise ValueError(f"Expected eligible rows, rejected {dict(rejected)}")
    parts = {"train": [], "val": [], "test": []}
    speakers, prompts = {}, {}
    for row in valid:
        split = row["split"]
        if split not in parts or not row["speaker"]:
            raise ValueError("Missing speaker or invalid split")
        if speakers.setdefault(row["speaker"], split) != split:
            raise ValueError("Speaker overlap across splits")
        if prompts.setdefault(row["text"].replace(" ", ""), split) != split:
            raise ValueError("Prompt overlap across splits")
        parts[split].append(row)
    if not all(parts.values()):
        raise ValueError("All three splits must be non-empty")
    return parts


def _evaluate(head, rows, vocab):
    head.eval()
    groups = defaultdict(list)
    for row in rows:
        groups[row["speaker"]].append(row)
    by_speaker = {}
    for i, speaker in enumerate(sorted(groups), 1):
        group = sorted(groups[speaker], key=lambda r: len(r["x"]))
        by_speaker[str(i)] = dict(_score(head, group, vocab), utterances=len(group))
    scores = by_speaker.values()
    totals = {k: sum(s[k] for s in scores) for k in ("edits", "chars", "exact", "utterances")}
    return dict(totals, cer=totals["edits"]/totals["chars"],
                loss=sum(s["loss"] * s["utterances"] for s in scores)/len(rows),
                macro_cer=sum(s["cer"] for s in scores)/len(scores),
                by_speaker=by_speaker)


def _rank(score):
    return score["cer"], score["loss"]


def _fit(name, head, parts, vocab):
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.01)
    rng = random.Random(SEED)
    order = list(parts["train"])
    history = []
    best = None
    for epoch in range(1, EPOCHS + 1):
        head.train()
        # Group similar lengths within random pools to limit wasted CTC work.
        rng.shuffle(order)
        batches = []
        for start in range(0, len(order), 16 * BATCH):
            pool = sorted(order[start:start + 16 * BATCH], key=lambda r: len(r["x"]))
            batches.extend(pool[i:i+BATCH] for i in range(0, len(pool), BATCH))
        rng.shuffle(batches)
        total = 0.
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            loss, _ = _step(head, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += len(batch) * loss.item()
        val = _evaluate(head, parts["val"], vocab)
        history.append(dict(epoch=epoch, train_step_loss=total/len(order),
                            val_cer=val["cer"], val_loss=val["loss"]))
        print(f"{name} epoch {epoch} val CER {val['cer']:.4f}", flush=True)
        if best is None or _rank(val) < _rank(best):
            best, best_epoch = val, epoch
            state = deepcopy(head.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break
    head.load_state_dict(state, strict=True)
    return best, best_epoch, history


def train(rows, bundle, outdir):
    """Fit heads on frozen features. Test scores never affect model selection."""
    model, vocab, _ = bundle
    fc = model.decoder.ctcdecoder.fc
    if not isinstance(fc, nn.Linear) or fc.in_features != 256 or fc.out_features != len(vocab):
        raise ValueError("Expected the base CTC projection")
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(3, previous_threads))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            parts = _parts(rows, vocab)
            base = deepcopy(fc).cpu().float().eval()
            heads = dict(base=base, linear=deepcopy(base).requires_grad_(True),
                         temporal=TemporalHead(deepcopy(base)).requires_grad_(True))
            val = {"base": _evaluate(base, parts["val"], vocab)}
            epochs, history = {}, {}
            for name in ("linear", "temporal"):
                val[name], epochs[name], history[name] = _fit(name, heads[name], parts, vocab)
            winner = min(val, key=lambda name: _rank(val[name]))
            test = {k: _evaluate(h, parts["test"], vocab) for k, h in heads.items()}
    finally:
        torch.set_num_threads(previous_threads)
    metrics = dict(counts={k: len(v) for k, v in parts.items()},
                   groups={k: len({r["speaker"] for r in v}) for k, v in parts.items()},
                   parameters={k: sum(p.numel() for p in h.parameters()) for k, h in heads.items()},
                   seed=SEED, batch_size=BATCH, lr=LR, patience=PATIENCE, max_epochs=EPOCHS,
                   decoder="greedy_ctc", blank=BLANK, selection=["val_cer", "val_loss"],
                   winner=winner, val=val, test=test, best_epoch=epochs, history=history)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        for name in ("linear", "temporal"):
            torch.save(heads[name].state_dict(), Path(tmp) / f"{name}.pt")
        (Path(tmp) / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for filename in ("linear.pt", "temporal.pt", "metrics.json"):
            path = Path(tmp) / filename
            os.chmod(path, 0o600)
            os.replace(path, outdir / filename)
    return metrics
