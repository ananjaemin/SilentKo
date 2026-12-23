"""Local OLKAVS CTC adaptation. Inputs are frozen per-frame features in RAM."""
from collections import Counter
from copy import deepcopy
import json
import os
import random
import re
import tempfile
import unicodedata

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from lipread import grp2char
from metrics import distance
from vocabulary.utils import char2grp

SEED = 538
BLANK, EOS = 3, 2
BATCH = 12
EPOCHS = 12
LR = 0.0003


def _normalize(raw):
    # OLKAVS sometimes supplies two readings. Prefer the upstream first
    # reading unless it contains symbols we cannot represent.
    def reading(m):
        a, b = m.groups()
        return a if re.fullmatch(r"[가-힣 ]+", a) else b

    text = unicodedata.normalize("NFC", raw)
    text = re.sub(r"\(([^()]+)\)\s*/?\s*\(([^()]+)\)", reading, text)
    text = text.replace("%", "퍼센트")
    text = re.sub(r"""[.,?!;:…“”‘’"'·~。，？！()\[\]]""", "", text)
    return " ".join(text.split())


def _prepare(rows, vocab):
    if [vocab.get(i) for i in range(5)] != ["<pad>", "<sos>", "<eos>", "<unk>", " "]:
        raise ValueError("Unexpected OLKAVS special token mapping")
    index = {value: key for key, value in vocab.items()}
    valid = []
    rejected = Counter()
    for row in rows:
        text = _normalize(row["text"])
        if not re.fullmatch(r"[가-힣]+(?: [가-힣]+)*", text):
            rejected["unsupported_text"] += 1
            continue
        x = row["x"]
        if (x.ndim != 2 or x.shape[1] != 256 or x.device.type != "cpu"
                or x.dtype != torch.float32 or not torch.isfinite(x).all()):
            rejected["invalid_features"] += 1
            continue
        # Upstream train.py drops SOS. The target length still includes EOS.
        ids = [index[c] for c in char2grp(text)] + [EOS]
        if len(x) < len(ids) + sum(a == b for a, b in zip(ids, ids[1:])):
            rejected["ctc_too_short"] += 1
            continue
        valid.append(dict(row, x=x.detach(), text=text, target=torch.tensor(ids)))
    return valid, rejected


def _split(rows):
    # Hold out whole speakers when possible. A single speaker can have many sessions.
    for key in ("speaker", "session"):
        groups = sorted({r[key] for r in rows})
        if len(groups) < 3 or not all(groups):
            continue
        random.Random(SEED).shuffle(groups)
        n = max(1, round(len(groups) * .15))
        assignment = {g: ("test" if i < n else "val" if i < 2*n else "train")
                      for i, g in enumerate(groups)}
        parts = {"train": [], "val": [], "test": []}
        seen = set()
        for part in parts:
            for r in rows:
                # Spacing differences do not make a new prompt.
                if assignment[r[key]] == part and r["text"].replace(" ", "") not in seen:
                    parts[part].append(r)
            seen.update(r["text"].replace(" ", "") for r in parts[part])
        if all(parts.values()):
            return key, parts
    raise ValueError("Cannot form three independent, prompt-disjoint groups")


def _step(head, batch):
    features = pad_sequence([r["x"] for r in batch], batch_first=True)
    logits = head(features)
    labels = torch.cat([r["target"] for r in batch])
    lengths = [len(r["x"]) for r in batch]
    target_lengths = [len(r["target"]) for r in batch]
    loss = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), labels,
                      lengths, target_lengths, blank=BLANK)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite CTC loss")
    return loss, logits


@torch.no_grad()
def _score(head, rows, vocab):
    edits = chars = exact = 0
    total_loss = 0.
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i+BATCH]
        loss, logits = _step(head, batch)
        total_loss += len(batch) * loss.item()
        for row, prediction in zip(batch, logits.argmax(-1)):
            ids = prediction[:len(row["x"])].unique_consecutive().tolist()
            if EOS in ids:
                ids = ids[:ids.index(EOS)]
            text = grp2char("".join(vocab[i] for i in ids if i > BLANK)).strip()
            edits += distance(row["text"], text)
            chars += len(row["text"])
            exact += int(row["text"] == text)
    return dict(loss=total_loss/len(rows), cer=edits/chars, edits=edits,
                chars=chars, exact=exact)


def train(rows, bundle, outdir):
    """Save only the best trained candidate and anonymous metrics. Never install it."""
    model, vocab, _ = bundle
    head = deepcopy(model.decoder.ctcdecoder.fc).cpu().float()
    if head.in_features != 256 or head.out_features != len(vocab):
        raise ValueError("Unexpected CTC projection")
    head.requires_grad_(True)
    valid, rejected = _prepare(rows, vocab)
    group_key, parts = _split(valid)
    counts = {k: len(v) for k, v in parts.items()}
    rejected["overlapping_prompt"] = len(valid) - sum(counts.values())
    group_counts = {k: len({r[group_key] for r in v}) for k, v in parts.items()}
    baseline = {k: _score(head, v, vocab) for k, v in parts.items() if k != "test"}
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=.01)
    rng = random.Random(SEED)
    best_pair = (float("inf"), float("inf"))
    history = []
    for epoch in range(1, EPOCHS+1):
        batch_order = parts["train"].copy()
        rng.shuffle(batch_order)
        train_loss = 0.
        for i in range(0, len(batch_order), BATCH):
            batch = batch_order[i:i+BATCH]
            optimizer.zero_grad(set_to_none=True)
            loss, _ = _step(head, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            train_loss += len(batch)*loss.item()
        val = _score(head, parts["val"], vocab)
        history.append(dict(epoch=epoch, train_step_loss=train_loss/len(batch_order), val=val))
        pair = val["cer"], val["loss"]
        if pair < best_pair:
            best_pair = pair
            best_epoch = epoch
            best_state = deepcopy(head.state_dict())
        if epoch - best_epoch >= 4:
            break
    # The test partition is accessed only after the candidate is frozen.
    head.load_state_dict(best_state, strict=True)
    baseline["test"] = _score(model.decoder.ctcdecoder.fc, parts["test"], vocab)
    best = {k: _score(head, v, vocab) for k, v in parts.items()}
    metrics = dict(
        input_rows=len(rows), rejected=dict(rejected), counts=counts,
        split_by=group_key, groups=group_counts, seed=SEED,
        parameters=sum(p.numel() for p in head.parameters()),
        batch_size=BATCH, lr=LR, decoder="greedy_ctc", blank=BLANK,
        baseline=baseline, best=best, best_epoch=best_epoch, history=history,
        recommend_head=all(best[k]["cer"] < baseline[k]["cer"] for k in ("val", "test")),
    )
    outdir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        weights = os.path.join(tmp, "head.pt")
        report = os.path.join(tmp, "metrics.json")
        torch.save(best_state, weights)
        with open(report, "w", encoding="utf-8") as f:
            json.dump(metrics, f, allow_nan=False, indent=2)
            f.write("\n")
        for path in (weights, report):
            os.chmod(path, 0o600)
            os.replace(path, outdir / os.path.basename(path))
    return metrics
