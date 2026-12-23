"""Offline OLKAVS video-only inference on RGB mouth crops."""
import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "upstream"
sys.path.insert(0, str(SOURCE))
from avsr.utils.model_builder import build_model
from avsr.utils.search import SearchSequence
from vocabulary.utils import grp2char

WEIGHTS = ROOT / "weights/multiview_lip.pt"
VOCAB = SOURCE / "vocabulary/kor_grapheme.csv"


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256: {path}")


def load_model(device):
    verify(WEIGHTS, "f41d742380af11b72f9cafe178cd59d0a9016c02f5a976145f5f7595d44326a5")
    verify(VOCAB, "00a465a2b25c24e1f9962d407fc2648fe5ab58bef334378abede5293b3885c42")
    with VOCAB.open(encoding="utf-8-sig") as f:
        vocab = {int(row["id"]): row["char"] for row in csv.DictReader(f)}
    cfg = yaml.safe_load((SOURCE / "configs/v_inference.yaml").read_text())
    params = {k: v for k, v in cfg.items() if k in inspect.signature(build_model).parameters}
    model = build_model(len(vocab), 0, pass_visual_frontend=False, verbose=False, **params)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    # The upstream hybrid search uses NumPy. Keep both decoder heads on CPU.
    model.encoder.to(device)
    model.medium.to(device)
    return model, vocab, cfg


def install_ctc_head(bundle, path):
    """Opt in for this process only. Never modify the base checkpoint."""
    from multi_train import install_head
    install_head(bundle, path)


def prepare(rgb):
    if (rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (96, 96, 3)
            or not 1 <= len(rgb) <= 300):
        raise ValueError("Expected 1–300 RGB uint8 frames of 96×96 mouth crops at 30 fps")
    bgr = torch.from_numpy(rgb[..., ::-1].copy()).float()
    std, mean = torch.std_mean(bgr)
    if std == 0:
        raise ValueError("Constant video cannot be normalized")
    return ((bgr - mean) / std).permute(3, 0, 1, 2).unsqueeze(0)


def decode(features, model, vocab, cfg, method):
    if method == "ctc":
        logits = model.decoder.ctcdecoder(features)
        ids = logits[0].argmax(-1).unique_consecutive().tolist()
    else:
        search = SearchSequence(model, len(vocab), method="hybrid",
                                max_len=cfg["max_len"], ctc_rate=cfg["ctc_rate"])
        # Run just the single-utterance search, bypassing WAV and multiprocessing.
        buffers = [torch.zeros((1, cfg["max_len"]), dtype=torch.long),
                   torch.zeros(1, dtype=torch.long)]
        result, _ = search._search(features, cfg["beam_size"], cfg["EndDetect_D"],
                                   cfg["EndDetect_M"], "cpu", 0, 1, buffers)
        ids = result[0].tolist()
    if 2 in ids:
        ids = ids[:ids.index(2)]
    return grp2char("".join(vocab[i] for i in ids if i >= 4)).strip()


@torch.inference_mode()
def encode_clip(rgb, bundle, device):
    model, vocab, cfg = bundle
    x = prepare(rgb).to(device)
    features = model.medium(model.encoder(x, torch.tensor([len(rgb)]))).cpu()
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite visual features")
    return features


@torch.inference_mode()
def predict(rgb, bundle, device, method):
    return decode(encode_clip(rgb, bundle, device), *bundle, method)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clips", nargs="+", type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--method", choices=["hybrid", "ctc"], default="hybrid")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--ctc-head", type=Path, help="Optional local weights for --method ctc")
    p.add_argument("--lora", type=Path, help="Optional visual encoder adapter")
    p.add_argument("--beam", type=int, choices=[1,3,5], help="Opt into corrected hybrid search with up to N candidates")
    p.add_argument("--ctc-rate", type=float, choices=[0.4,0.6,0.8])
    args = p.parse_args()
    if args.beam and args.method != "hybrid":
        p.error("--beam requires --method hybrid")
    if args.ctc_rate is not None and not args.beam:
        p.error("--ctc-rate requires --beam")
    if args.lora and args.ctc_head:
        p.error("Choose a single adaptation for evaluation")
    if args.ctc_head and args.method != "ctc":
        p.error("--ctc-head requires --method ctc")
    torch.set_num_threads(2)
    bundle = load_model(args.device)
    if args.lora:
        from lora_model import load
        load(bundle, args.lora)
    if args.ctc_head:
        install_ctc_head(bundle, args.ctc_head)
    for path in args.clips:
        frames = np.load(path, allow_pickle=False)
        for i in range(args.repeat):
            start = time.perf_counter()
            extra = {}
            if args.beam:
                from beam_decoder import decode_nbest
                rate = args.ctc_rate or bundle[2]["ctc_rate"]
                candidates = decode_nbest(encode_clip(frames, bundle, args.device),
                                          bundle, args.beam, rate, legacy=False)
                text = candidates[0]["text"]
                extra = dict(beam=args.beam, ctc_rate=rate, candidates=candidates)
            else:
                text = predict(frames, bundle, args.device, args.method)
            print(json.dumps(dict(clip=path.stem, device=args.device, method=args.method,
                                  run=i+1, frames=len(frames), text=text,
                                  seconds=round(time.perf_counter()-start, 4), **extra),
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
