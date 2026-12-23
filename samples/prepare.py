"""Extract the frontal lip region of the two OLKAVS README previews only.

The previews come from AI Hub data. Do not redistribute the generated arrays.
"""
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "upstream" / "assets"
# SHA-256, count at 25 fps, left/top/side. Coordinates are for the full GIF.
PREVIEWS = (
    ("156a699ea57ffe70421be0288ca9f8488448cc450f1a015f0c26012e2b2126c4", 93, 229, 142, 22),
    ("7987c398bca67d1f8ea90566160f8ea30b692642d14729f8a3f787ba6cd4aa27", 150, 228, 135, 24),
)


def extract(index: int) -> np.ndarray:
    digest, count, left, top, size = PREVIEWS[index]
    path = SOURCE / f"sample_{index}.gif"
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected preview version: {path}")
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            roi = frame[top:top + size, left:left + size]
            frames.append(cv2.resize(roi, (96, 96), interpolation=cv2.INTER_LINEAR))
    finally:
        cap.release()
    if len(frames) != count:
        raise ValueError(f"Expected {count} frames, got {len(frames)}: {path}")
    # Select the source frame displayed at the center of each 30 Hz interval.
    times = (np.arange(round(count * 30 / 25)) + 0.5) / 30
    indices = np.minimum((times * 25).astype(int), count - 1)
    return np.ascontiguousarray(np.stack(frames)[indices, :, :, ::-1])


if __name__ == "__main__":
    for i in range(len(PREVIEWS)):
        rgb = extract(i)
        dest = OUT / f"sample_{i}.npy"
        np.save(dest, rgb, allow_pickle=False)
        print(dest.name, rgb.shape, rgb.dtype)
