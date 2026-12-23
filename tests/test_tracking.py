"""Camera-free tests using the public frontal panel of the OLKAVS preview GIF."""
from pathlib import Path
import unittest

import cv2
import numpy as np

from tracking import MouthTracker


def preview(index=0, count=1):
    path = Path(__file__).resolve().parents[1] / f"upstream/assets/sample_{index}.gif"
    cap = cv2.VideoCapture(str(path))
    try:
        for _ in range(count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode {path}")
            yield cv2.resize(frame[90:180, 160:320], (640, 360))
    finally:
        cap.release()


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = MouthTracker()
        self.addCleanup(self.tracker.close)

    def test_front_view(self):
        for i, ref_y in enumerate([250, 225]):
            for j, frame in enumerate(preview(i, 8)):
                rgb, rect, status = self.tracker.track(frame, 1000*i + j*40)
                self.assertIsNotNone(rect, status)
                x, y, w, h = rect
                self.assertEqual(w, h)
                self.assertAlmostEqual(x+w/2, 320, delta=12)
                self.assertAlmostEqual(y+h/2, ref_y, delta=12)
                self.assertEqual(rgb.shape, (96, 96, 3))
                self.assertEqual(rgb.dtype, np.uint8)
                expected = cv2.resize(frame[y:y+h, x:x+w], (96, 96))
                np.testing.assert_array_equal(rgb, expected[..., ::-1])

    def test_multiple(self):
        frame = next(preview())[:, 160:480]
        result = self.tracker.track(np.hstack([frame, frame]), 40)
        self.assertEqual(result[:2], (None, None))
        self.assertIn("한 사람", result[2])

    def test_invalid_or_lost(self):
        for frame in [None, np.zeros((2, 3)), np.zeros((360, 640, 3), np.uint8)]:
            self.assertEqual(self.tracker.track(frame, 0)[:2], (None, None))
        self.assertIsNotNone(self.tracker.track(next(preview()), 0)[0])
        self.assertIsNone(self.tracker.track(np.zeros_like(next(preview())), 40)[0])
        self.tracker.close()
        with self.assertRaises(RuntimeError):
            self.tracker.track(next(preview()), 80)


if __name__ == "__main__":
    unittest.main()
