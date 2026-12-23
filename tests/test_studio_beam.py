"""Check candidate review without accessing the physical camera."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile
import unittest
from pathlib import Path
import numpy as np
from studio import QApplication, Studio, ROOT

class StudioBeamTest(unittest.TestCase):
    def test_review_candidates(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            w = Studio(Path(tmp))
            try:
                self.assertEqual(w.decoder.currentIndex(), 0)
                w.decoder.setCurrentIndex(1)
                w.stats = {}
                w.state = 'processing'
                w.recognizer.beam = True
                w.recognizer.clip = np.load(ROOT/'samples/sample_0.npy', allow_pickle=False)
                w.recognizer.start()
                self.assertTrue(w.recognizer.wait(60000))
                app.processEvents()
                self.assertEqual(w.state, 'review')
                self.assertEqual(w.meta.get('decoder'), 'beam5_ctc0.4', w.meta.get('error'))
                self.assertEqual(w.alternatives.count(), 5)
                w.alternatives.setCurrentIndex(1)
                self.assertEqual(w.output.text(), w.meta['candidates'][1])
                self.assertEqual(w.meta['prediction'], w.meta['candidates'][0])
                w.discard()
                self.assertTrue(w.alternatives.isHidden())
                self.assertFalse(list(Path(tmp).iterdir()))
            finally:
                w.recognizer.wait()
                w.state = 'idle'
                w.close()
