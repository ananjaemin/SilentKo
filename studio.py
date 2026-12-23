"""Local-only recording studio for SilentKo. No audio or network inputs."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal, QUrl
from PySide6.QtGui import QImage, QPixmap, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QComboBox, QHBoxLayout, QLabel, QPushButton,
    QProgressBar, QVBoxLayout, QWidget, QMessageBox,
)

from collection import PLAN, finalize, cer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "recordings"
PERSONAL = ROOT / "weights/personal/linear80.pt"
LIMIT = 9.5
SPLITS = {"pilot": "준비 운동", "train": "개인화 학습", "test": "평가"}
MODES = {"silent": "소리 없이", "voiced": "소리 내어"}


def save_take(root, prompt, clip, metadata):
    """Commit both files together. Never replace a previous take."""
    folder = root / prompt["split"]
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".take-", dir=folder))
    try:
        np.save(temp / "mouth.npy", clip, allow_pickle=False)
        record = {**metadata, **prompt, "format": "RGB uint8 THWC", "fps": 30,
                  "created": datetime.now(timezone.utc).isoformat()}
        (temp / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
        temp.rename(folder / prompt["id"])
    finally:
        if temp.exists():
            shutil.rmtree(temp)


class Camera(QThread):
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.latest = None
        self.frames = None

    def begin(self):
        with self.lock:
            self.frames = []

    def finish(self):
        with self.lock:
            frames, self.frames = self.frames, None
            return frames, time.monotonic()

    def run(self):
        cap = tracker = None
        try:
            from tracking import MouthTracker
            tracker = MouthTracker()
            cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                raise RuntimeError("카메라를 열 수 없습니다. 시스템 설정의 개인정보 보호 및 보안에서 카메라 권한을 확인하세요.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            last_ms = -1
            while not self.isInterruptionRequested():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("카메라 연결이 끊겼습니다. 다시 켜 주세요.")
                now = time.monotonic()
                last_ms = max(last_ms + 1, int(now * 1000))
                crop, box, message = tracker.track(frame, last_ms)
                if box is not None:
                    x, y, w, h = map(int, box)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (180, 230, 73), 3)
                preview = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 1)
                with self.lock:
                    if self.frames is not None:
                        self.frames.append((now, crop))
                    self.latest = (now, preview, crop, message)
        except Exception as e:
            self.failed.emit(str(e))
        finally:
            if cap is not None:
                cap.release()
            if tracker is not None:
                tracker.close()


class Recognizer(QThread):
    result = Signal(object)

    def __init__(self):
        super().__init__()
        self.bundle = None
        self.beam = False
        self.personal = False
        self.loaded_personal = False

    def run(self):
        try:
            import torch
            from lipread import load_model, predict
            torch.set_num_threads(2)
            if self.bundle is None or self.personal != self.loaded_personal:
                self.device = "mps" if torch.backends.mps.is_available() else "cpu"
                fresh = load_model(self.device)
                if self.personal:
                    from lipread import install_ctc_head
                    install_ctc_head(fresh, PERSONAL)
                self.bundle = fresh
                self.loaded_personal = self.personal
            start = time.monotonic()
            candidates = []
            if self.beam:
                from beam_decoder import decode_nbest
                from lipread import encode_clip
                features = encode_clip(self.clip, self.bundle, self.device)
                candidates = [r["text"] for r in decode_nbest(features, self.bundle, 5, .4)]
                text = candidates[0]
            else:
                text = predict(self.clip, self.bundle, self.device, "hybrid")
            self.result.emit(dict(prediction=text, seconds=time.monotonic()-start,
                                  device=self.device, candidates=candidates,
                                  decoder="beam5_ctc0.4" if self.beam else "hybrid", model="personal/linear80.pt" if self.personal else "multiview_lip.pt"))
        except Exception as e:
            self.result.emit({"error": str(e)})
        finally:
            self.clip = None


def label(text="", name="", center=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(name)
    if center:
        widget.setAlignment(Qt.AlignCenter)
    return widget


def button(text, action, name=""):
    widget = QPushButton(text)
    widget.setObjectName(name)
    widget.setFocusPolicy(Qt.NoFocus)
    widget.clicked.connect(action)
    return widget


def show_image(widget, rgb):
    h, w, _ = rgb.shape
    img = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
    widget.setPixmap(QPixmap.fromImage(img).scaled(widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class Studio(QWidget):
    def __init__(self, root=DATA):
        super().__init__()
        self.root = root
        self.camera = None
        self.recognizer = Recognizer()
        self.recognizer.result.connect(self.review)
        self.pending = None
        self.state = "idle"
        self.valid = False
        self.setWindowTitle("SilentKo  ·  입모양 수집")
        self.setMinimumSize(820, 670)
        self.resize(930, 745)
        self.setStyleSheet("""
            QWidget { background:#10141b; color:#eef3f7; font: 15px 'Apple SD Gothic Neo'; }
            QLabel#brand { font-size:24px; font-weight:700; }
            QLabel#muted { color:#adb9c8; font-size:14px; }
            QLabel#accent { color:#77e4cd; font-weight:600; }
            QLabel#prompt { font-size:27px; font-weight:600; }
            QLabel#result { font-size:18px; }
            QLabel#video { background:#06090d; color:#9aa9bb; border-radius:12px; }
            QPushButton, QComboBox { background:#252e3a; border-radius:8px; padding:10px 16px; }
            QPushButton:hover { background:#354354; }
            QPushButton#main { background:#7fe5cd; color:#0a2524; font-weight:bold; }
            QPushButton#stop { background:#ff877d; color:#250e0c; }
            QPushButton:disabled, QPushButton#main:disabled { color:#748193; background:#1b222d; }
            QProgressBar { border:0; background:#29323e; border-radius:3px; }
            QProgressBar::chunk { background:#7fe5cd; border-radius:3px; }
        """)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 24)
        outer.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(label("SilentKo", "brand"))
        header.addWidget(label("  /  입모양 수집", "muted"))
        header.addStretch()
        self.decoder = QComboBox()
        self.decoder.addItems(["기본 인식", "후보 5개 · 실험용"])
        if PERSONAL.is_file():
            self.decoder.addItem("개인화 · 후보 5개")
        self.decoder.setFocusPolicy(Qt.NoFocus)
        header.addWidget(self.decoder)
        self.split = QComboBox()
        self.split.addItems(SPLITS.values())
        self.split.setFocusPolicy(Qt.NoFocus)
        header.addWidget(self.split)
        self.count = label("", "accent")
        header.addWidget(self.count)
        outer.addLayout(header)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(5)
        outer.addWidget(self.progress)
        self.mode = label("", "accent", True)
        outer.addWidget(self.mode)
        self.prompt_label = label("", "prompt", True)
        self.prompt_label.setWordWrap(True)
        self.prompt_label.setMinimumHeight(64)
        outer.addWidget(self.prompt_label)
        middle = QHBoxLayout()
        self.video = label("카메라를 켜고 정면을 바라보세요", "video", True)
        self.video.setMinimumSize(440, 240)
        self.video.setSizePolicy(self.video.sizePolicy().Policy.Ignored, self.video.sizePolicy().Policy.Ignored)
        middle.addWidget(self.video, 1)
        panel = QVBoxLayout()
        panel.addWidget(label("저장될 입 주변", "muted", True))
        self.mouth = label("96 × 96", "video", True)
        self.mouth.setFixedSize(154,154)
        panel.addWidget(self.mouth, 0, Qt.AlignHCenter)
        self.tracking = label("카메라 꺼짐", "muted", True)
        self.tracking.setFixedWidth(205)
        self.tracking.setWordWrap(True)
        panel.addWidget(self.tracking)
        self.cam_btn = button("카메라 켜기", self.toggle_camera)
        panel.addWidget(self.cam_btn)
        middle.addLayout(panel)
        outer.addLayout(middle, 1)
        self.status = label("스페이스바로 녹화를 시작하고 끝냅니다. 최대 9.5초", "accent")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self.output = label("녹화 후 이곳에 인식 결과가 표시됩니다.", "result")
        self.output.setWordWrap(True)
        self.output.setMinimumHeight(48)
        self.output.setTextInteractionFlags(Qt.TextSelectableByMouse)
        outer.addWidget(self.output)
        self.alternatives = QComboBox()
        self.alternatives.setFocusPolicy(Qt.NoFocus)
        self.alternatives.currentTextChanged.connect(self.output.setText)
        self.alternatives.hide()
        outer.addWidget(self.alternatives)
        tools = QHBoxLayout()
        self.skip = button("건너뛰기", self.next_prompt)
        self.retry = button("다시 녹화", self.discard)
        self.record = button("녹화 시작   Space", self.toggle_record, "main")
        self.save = button("저장 후 다음", self.commit, "main")
        for b in (self.skip, self.retry, self.record, self.save):
            tools.addWidget(b)
        outer.addLayout(tools)
        footer = QHBoxLayout()
        footer.addWidget(label("마이크 사용 안 함   ·   저장을 누르면 입 주변 영상과 인식 기록이 이 Mac에 남습니다.", "muted"))
        footer.addStretch()
        footer.addWidget(button("저장 폴더", self.open_folder))
        outer.addLayout(footer)
        self.split.currentIndexChanged.connect(self.refresh)
        self.refresh()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

    def open_folder(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.root)))

    def refresh(self):
        split = list(SPLITS)[self.split.currentIndex()]
        items = [p for p in PLAN if p["split"] == split]
        self.todo = [p for p in items if not (self.root / split / p["id"] / "record.json").exists()]
        done = len(items) - len(self.todo)
        self.count.setText(f"  {done} / {len(items)}")
        self.progress.setRange(0, len(items))
        self.progress.setValue(done)
        self.display_prompt()

    def display_prompt(self):
        self.prompt = self.todo[0] if self.todo else None
        if self.prompt:
            self.mode.setText(MODES[self.prompt["mode"]] + " 읽어 주세요")
            self.prompt_label.setText(self.prompt["text"])
        else:
            self.mode.setText("수집 완료")
            self.prompt_label.setText("다음 문장 묶음을 선택하세요")
        self.output.clear()
        self.status.setText("스페이스바로 녹화를 시작하고 끝냅니다. 최대 9.5초")
        self.controls()

    def next_prompt(self):
        self.todo.append(self.todo.pop(0))
        self.display_prompt()

    def controls(self):
        idle = self.state == "idle"
        recording = self.state == "recording"
        self.split.setEnabled(idle)
        self.decoder.setEnabled(idle)
        if idle:
            self.alternatives.clear()
            self.alternatives.hide()
        self.cam_btn.setEnabled(idle or (self.camera is not None and not recording))
        self.skip.setEnabled(idle and len(self.todo)>1)
        self.retry.setEnabled(self.state == "review")
        self.record.setEnabled(recording or (idle and self.valid and self.prompt is not None))
        self.record.setText("녹화 종료   Space" if recording else "녹화 시작   Space")
        self.record.setObjectName("stop" if recording else "main")
        self.record.style().polish(self.record)
        self.save.setEnabled(self.state == "review")

    def toggle_camera(self):
        if self.camera:
            self.stop_camera()
            return
        self.camera = Camera()
        self.camera.failed.connect(self.camera_error)
        self.cam_btn.setText("카메라 끄기")
        self.tracking.setText("연결 중…")
        self.camera.start()

    def stop_camera(self):
        if self.camera:
            self.camera.requestInterruption()
            self.camera.wait()
            self.camera = None
        self.valid = False
        self.cam_btn.setText("카메라 켜기")
        self.video.setText("카메라 꺼짐")
        self.mouth.setText("96 × 96")
        self.tracking.setText("녹화본 반복 재생" if self.pending is not None else "카메라 꺼짐")
        self.controls()

    def camera_error(self, reason):
        if self.sender() != self.camera:
            return
        if self.state == "recording":
            self.state = "idle"
        self.stop_camera()
        self.status.setText(reason)

    def tick(self):
        now = time.monotonic()
        if self.camera and self.camera.latest is not None:
            stamp, frame, crop, msg = self.camera.latest
            valid = crop is not None and now-stamp < 0.5
            if self.valid != valid:
                self.valid = valid
                self.controls()
            show_image(self.video, frame)
            if self.state in ("idle", "recording"):
                self.tracking.setText(msg if now-stamp < 0.5 else "카메라 응답 대기")
                if valid:
                    show_image(self.mouth, crop)
                else:
                    self.mouth.setText("입술 추적 중")
        if self.state == "recording":
            elapsed = now-self.start_time
            self.status.setText(f"●  녹화 중    {elapsed:.1f} / {LIMIT}초    ·    Space 종료    Esc 취소")
            if elapsed >= LIMIT:
                self.toggle_record()
        if self.pending is not None:
            clip = self.pending
            show_image(self.mouth, clip[int((now-self.playback)*30)%len(clip)])

    def toggle_record(self):
        if self.state == "idle" and self.record.isEnabled():
            self.output.clear()
            self.start_time = time.monotonic()
            self.camera.begin()
            self.state = "recording"
        elif self.state == "recording":
            frames, end = self.camera.finish()
            try:
                self.pending, self.stats = finalize(frames, end)
            except ValueError as e:
                self.state = "idle"
                self.status.setText(f"다시 녹화해 주세요. {e}")
            else:
                self.playback = time.monotonic()
                self.state = "processing"
                self.status.setText("이 Mac에서 인식 중…  첫 실행은 모델을 불러옵니다.")
                self.tracking.setText("녹화본 반복 재생")
                self.recognizer.beam = self.decoder.currentIndex() in (1, 2)
                self.recognizer.personal = self.decoder.currentIndex() == 2
                self.recognizer.clip = self.pending
                self.recognizer.start()
        self.controls()

    def review(self, result):
        self.state = "review"
        self.meta = {"quality": self.stats, **result}
        if "error" in result:
            self.status.setText("인식 실패 · 영상과 정답은 저장할 수 있습니다.")
            self.output.setText(result["error"][:150])
        else:
            text = result["prediction"]
            score = cer(self.prompt["text"], text)
            self.meta["cer"] = score
            self.status.setText(f"문자 오류율 {score:.1%}    ·    {result['seconds']:.2f}초    ·    읽은 문장이 맞으면 저장하세요.")
            self.output.setText(text or "인식된 글자가 없습니다.")
            if result.get("candidates"):
                self.alternatives.addItems(result["candidates"])
                self.alternatives.show()
                self.status.setText(f"첫 후보 오류율 {score:.1%} · {result['seconds']:.2f}초 · 후보를 바꿔도 평가는 첫 후보 기준입니다.")
        self.controls()

    def discard(self):
        if self.state == "recording":
            self.camera.finish()
        self.pending = None
        self.state = "idle"
        if self.camera is None:
            self.stop_camera()
        self.output.clear()
        self.status.setText("저장하지 않았습니다. 같은 문장을 다시 녹화할 수 있습니다.")
        self.controls()

    def commit(self):
        try:
            save_take(self.root, self.prompt, self.pending, self.meta)
        except OSError as e:
            self.status.setText(f"저장 실패 · {e}")
            return
        self.pending = None
        self.state = "idle"
        if self.camera is None:
            self.stop_camera()
        self.refresh()
        self.status.setText("저장했습니다. 다음 문장의 발화 방식을 확인하세요.")

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Space, Qt.Key_Escape):
            if not event.isAutoRepeat():
                if event.key() == Qt.Key_Space:
                    self.toggle_record()
                elif self.state in ("recording", "review"):
                    self.discard()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.state != "idle" and QMessageBox.question(
                self, "종료", "저장하지 않은 녹화를 버리고 종료할까요?") != QMessageBox.Yes:
            event.ignore()
            return
        self.timer.stop()
        self.stop_camera()
        self.recognizer.wait()
        event.accept()


if __name__ == "__main__":
    os.umask(0o077)
    app = QApplication(sys.argv)
    app.setApplicationName("SilentKo")
    window = Studio()
    window.show()
    if "--smoke" in sys.argv:
        from tracking import MouthTracker
        from lipread import load_model, predict
        import torch
        torch.set_num_threads(2)
        tracker = MouthTracker()
        tracker.close()
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        clip = np.load(ROOT / "samples/sample_0.npy", allow_pickle=False)
        print("SilentKo", torch.__version__, device, predict(clip, load_model(device), device, "ctc"))
        QTimer.singleShot(400, window.close)
    sys.exit(app.exec())
