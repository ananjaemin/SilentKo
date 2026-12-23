#!/bin/bash
# Prepare the Python environment, OLKAVS code, face model and SilentKo.app. Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")"

OLKAVS=af2feda3e3ac91ff3fef2454fcee662366ce9f4b
FACE_URL=https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
FACE_SHA=64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff

command -v uv >/dev/null || { echo "uv가 필요합니다: https://docs.astral.sh/uv/"; exit 1; }
xcode-select -p >/dev/null 2>&1 || { echo "먼저 xcode-select --install 을 실행하세요."; exit 1; }

[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-macos.txt

[ -d upstream/.git ] || git clone https://github.com/IIP-Sogang/olkavs-avspeech.git upstream
git -C upstream checkout --quiet "$OLKAVS"
.venv/bin/python samples/prepare.py

mkdir -p weights
if [ ! -f weights/face_landmarker.task ]; then
  curl -fL "$FACE_URL" -o weights/face_landmarker.part
  echo "$FACE_SHA  weights/face_landmarker.part" | shasum -a 256 -c -
  mv weights/face_landmarker.part weights/face_landmarker.task
fi

sh macos/build.sh

if [ -f weights/multiview_lip.pt ]; then
  echo "준비됐습니다. open SilentKo.app 으로 실행하세요."
else
  echo "마지막으로 README의 안내에 따라 weights/multiview_lip.pt 를 받아 두세요."
fi
