"""Exercise Qt, the actual tracker and recognizer with a replay camera."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path
import json
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from studio import Studio, save_take
from test_tracking import preview


class Replay:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0
        self.closed = False

    def isOpened(self):
        return True

    def set(self, *args):
        pass

    def read(self):
        time.sleep(.021)
        image = self.frames[self.index % len(self.frames)].copy()
        self.index += 1
        return True, image

    def release(self):
        self.closed = True


class StudioTest(unittest.TestCase):
    def until(self, predicate, timeout=30):
        end = time.monotonic()+timeout
        while not predicate():
            self.app.processEvents()
            time.sleep(.008)
            if time.monotonic()>end:
                self.fail(self.window.status.text() + " " + self.window.tracking.text())

    def test_replay(self):
        self.app = QApplication.instance() or QApplication([])
        camera = Replay(list(preview(count=93)))
        with tempfile.TemporaryDirectory() as temp, patch("studio.cv2.VideoCapture", return_value=camera):
            root = Path(temp)
            w = self.window = Studio(root)
            w.show()
            try:
                w.cam_btn.click()
                self.until(lambda: w.valid)
                QTest.keyClick(w, Qt.Key_Space)
                self.assertEqual(w.state, "recording")
                QTest.keyClick(w, Qt.Key_Escape)
                self.assertEqual(w.state, "idle")
                w.record.click()
                w.record.click()
                self.assertEqual(w.state, "idle")
                QTest.keyClick(w, Qt.Key_Space)
                self.until(lambda: time.monotonic()-w.start_time > 2.2)
                QTest.keyClick(w, Qt.Key_Space)
                self.until(lambda: w.state == "review")
                self.assertIn("cer", w.meta, w.meta)
                self.assertFalse(list(root.iterdir()))
                p = w.prompt
                w.save.click()
                dest = root / p["split"] / p["id"]
                self.assertEqual(sorted(f.name for f in dest.iterdir()), ["mouth.npy","record.json"])
                clip = np.load(dest / "mouth.npy", allow_pickle=False)
                meta = json.loads((dest / "record.json").read_text())
                self.assertEqual(clip.shape, (meta["quality"]["frames"],96,96,3))
                self.assertEqual(meta["text"], p["text"])
                self.assertNotEqual(w.prompt["id"], p["id"])
                with self.assertRaises(OSError):
                    save_take(root, p, clip, {})
                self.assertEqual(json.loads((dest / "record.json").read_text()),meta)
                restored = Studio(root)
                self.assertEqual(restored.prompt,w.prompt)
                restored.split.setCurrentIndex(1)
                self.assertEqual(restored.prompt["split"],"train")
                restored.close()
                w.cam_btn.click()
                self.assertTrue(camera.closed)
            finally:
                w.stop_camera()
                w.recognizer.wait()
                w.state = "idle"
                w.close()
