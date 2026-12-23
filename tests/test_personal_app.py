import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile
import unittest
from pathlib import Path
import numpy as np
from studio import Studio, QApplication, ROOT, PERSONAL

@unittest.skipUnless(PERSONAL.is_file(), "Run personalize.py first")
class PersonalAppTest(unittest.TestCase):
    def test_switch(self):
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            w=Studio(Path(tmp))
            self.assertEqual(w.decoder.itemText(2),"개인화 · 후보 5개")
            self.assertEqual(w.decoder.currentIndex(),0)
            worker=w.recognizer
            for personal in [True,False]:
                w.stats={}
                w.state="processing"
                worker.beam=True
                worker.personal=personal
                worker.clip=np.load(ROOT/'samples/sample_0.npy',allow_pickle=False)
                worker.start()
                self.assertTrue(worker.wait(60000))
                app.processEvents()
                self.assertNotIn("error",w.meta)
                self.assertEqual(w.meta["model"],"personal/linear80.pt" if personal else "multiview_lip.pt")
                self.assertEqual(w.alternatives.count(),5)
                weights=worker.bundle[0].decoder.ctcdecoder.fc.weight.detach()
                if personal:
                    first=weights.clone()
                else:
                    self.assertFalse(first.equal(weights))
                w.discard()
            w.close()
