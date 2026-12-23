import json
import unicodedata
import unittest

import numpy as np

from collection import PLAN, cer, finalize


class PlanTests(unittest.TestCase):
    def test_splits_and_order(self):
        self.assertEqual(len({p["id"] for p in PLAN}), len(PLAN))
        scripts = set()
        for split, count in (("pilot", 10), ("train", 80), ("test", 60)):
            tasks = [p for p in PLAN if p["split"] == split]
            texts = {p["text"] for p in tasks}
            self.assertTrue(texts.isdisjoint(scripts))
            self.assertEqual(len(texts), count)
            scripts.update(texts)
            for text in texts:
                self.assertRegex(text, r"^[가-힣]+( [가-힣]+)*$")
            if split == "train":
                self.assertEqual(len(tasks), count)
                self.assertTrue(all(t["mode"] == "silent" for t in tasks))
            else:
                self.assertEqual(len(tasks), 2 * count)
                for i in range(count):
                    a, b = tasks[2*i:2*i+2]
                    self.assertEqual(a["text"], b["text"])
                    order = ["silent", "voiced"]
                    self.assertEqual([a["mode"], b["mode"]], order[::-1] if i%2 else order)

    def test_cer_matches_phase_one(self):
        self.assertEqual(cer("바다.", unicodedata.normalize("NFD", "바다")), 0)
        self.assertEqual(cer("가 나", "가나"), 1/3)
        self.assertEqual(cer("안녕", ""), 1)
        self.assertEqual(cer("가", "나 다"), 3)
        with self.assertRaises(ValueError):
            cer(" ", "")


def sequence(rate=30, seconds=2):
    return [(40 + i/rate, np.full((96, 96, 3), i % 256, dtype=np.uint8))
            for i in range(rate * seconds)]


class QualityTests(unittest.TestCase):
    def test_identity_and_json(self):
        frames = sequence()
        result, stats = finalize(frames, 42)
        np.testing.assert_array_equal(result, np.stack([f for _, f in frames]))
        self.assertEqual(stats["source_fps"], 30)
        self.assertEqual(stats["frames"], 60)
        json.dumps(stats, allow_nan=False)

    def test_24fps_single_dropout(self):
        frames = sequence(rate=24)
        frames[10] = (frames[10][0], None)
        result, stats = finalize(frames, 42)
        self.assertEqual(result.shape, (60, 96, 96, 3))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(stats["tracking_ratio"], 47/48)
        self.assertNotIn(10, result[:, 0, 0, 0])
        self.assertAlmostEqual(stats["max_gap_s"], 2/24)
        self.assertEqual(result[-1, 0, 0, 0], 47)

    def test_tracking_gaps(self):
        frames = sequence()
        for misses in (range(0,60,4), range(25,32), range(7), range(53,60)):
            with self.subTest(misses=misses), self.assertRaises(ValueError):
                finalize([(t, None if i in misses else f) for i,(t,f) in enumerate(frames)],42)
        with self.assertRaises(ValueError):
            finalize(frames[:20] + frames[40:], 42)

    def test_invalid_captures(self):
        frames = sequence()
        static = [(t, frames[0][1]) for t,_ in frames]
        bad_shape = [(t, f[...,0]) for t,f in frames]
        for name, data, end in (
            ("empty", [], 42), ("short", frames[:10], 40.35), ("long", frames, 51),
            ("static", static, 42), ("slow", sequence(rate=10), 42),
            ("wrong format", bad_shape, 42), ("unordered", frames[::-1], 42),
            ("bad end", frames, float("nan")), ("end before last", frames, 41),
            ("all lost", [(t, None) for t,_ in frames], 42),
        ):
            with self.subTest(case=name), self.assertRaises(ValueError):
                finalize(data, end)


if __name__ == "__main__":
    unittest.main()
