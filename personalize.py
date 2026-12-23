"""Adapt the CTC head to your own silent takes. Everything stays on this computer."""
import argparse
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from collection import PLAN
from lipread import ROOT, load_model
from lora_model import prefix
from personal_fit import fit
from train_head import _prepare

TAKES = ROOT / "recordings/train"
OUT = ROOT / "weights/personal"


def collect(bundle, device, takes=TAKES):
    """Load the eighty training takes. Hold out twenty prompts to choose the epoch."""
    prompts = [p for p in PLAN if p["split"] == "train"]
    missing = sum(not (takes / p["id"] / "record.json").is_file() for p in prompts)
    if missing:
        raise ValueError(f"개인화 학습 문장 {len(prompts)}개 중 {missing}개를 아직 녹화하지 않았습니다.")
    random.Random(538).shuffle(prompts)
    rows = []
    for i, p in enumerate(prompts):
        folder = takes / p["id"]
        record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
        clip = np.load(folder / "mouth.npy", allow_pickle=False)
        if any(record.get(k) != v for k, v in p.items()) or len(clip) != record["quality"]["frames"]:
            raise ValueError(f"녹화 기록이 문장 목록과 맞지 않습니다: {p['id']}")
        rows.append(dict(text=p["text"], x=prefix(bundle, clip, device), speaker="personal",
                         session="local", split="train" if i < 60 else "val"))
    valid, rejected = _prepare(rows, bundle[1])
    if rejected:
        raise ValueError(f"학습에 쓸 수 없는 녹화가 있습니다. 더 천천히 다시 녹화해 주세요: {dict(rejected)}")
    return valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Training device")
    args = parser.parse_args()
    if OUT.exists():
        parser.error(f"이미 학습한 결과가 있습니다. 다시 하려면 폴더를 옮기세요: {OUT}")
    os.umask(0o077)
    torch.set_num_threads(4)
    encoder = "mps" if torch.backends.mps.is_available() else args.device
    bundle = load_model(encoder)
    try:
        rows = collect(bundle, encoder)
    except ValueError as e:
        parser.error(str(e))
    bundle[0].to(args.device)
    metrics = fit(rows, bundle, OUT, args.device)
    print(f"검증 20문장의 문자 오류율(greedy CTC): 원본 {metrics['base']['cer']:.1%}"
          f" → 개인화 {metrics['runs']['60']['linear']['cer']:.1%}")
    print("앱을 다시 열고 ‘개인화 · 후보 5개’를 선택하세요.")


if __name__ == "__main__":
    main()
