"""Reference comparisons on the two public clips, plus synthetic state checks."""
import unittest

import numpy as np
import torch

from beam_decoder import _advance, _ctc_scores, _Incremental, _unique, decode_nbest
from lipread import ROOT, SearchSequence, grp2char, load_model, prepare
from avsr.utils.search import ctc_label_scores


class BeamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.bundle = load_model('cpu')
        model = cls.bundle[0]
        cls.features = []
        with torch.no_grad():
            for i in (0, 1):
                rgb = np.load(ROOT / f'samples/sample_{i}.npy', allow_pickle=False)
                cls.features.append(model.medium(model.encoder(prepare(rgb), torch.tensor([len(rgb)]))))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.no_grad()
    def test_public_legacy_tokens(self):
        model, vocab, cfg = self.bundle
        for features in self.features:
            search = SearchSequence(model, len(vocab), method='hybrid',
                                    max_len=cfg['max_len'], ctc_rate=.6)
            buffers = [torch.zeros((1, cfg['max_len']), dtype=torch.long),
                       torch.zeros(1, dtype=torch.long)]
            output, _ = search._search(features, 1, cfg['EndDetect_D'],
                                       cfg['EndDetect_M'], 'cpu', 0, 1, buffers)
            ids = output[0].tolist()
            if 2 in ids:
                ids = ids[:ids.index(2)]
            expected = [i for i in ids if i > 3]
            result, = decode_nbest(features, self.bundle)
            self.assertEqual(result['tokens'], expected)
            self.assertEqual(result['text'], grp2char(''.join(vocab[i] for i in expected)).strip())
            corrected, = decode_nbest(features, self.bundle, legacy=False)
            self.assertEqual(corrected['tokens'], expected[:-1])

    def test_unique_and_ordered(self):
        for width, rate in ((3, .4), (5, .8)):
            results = decode_nbest(self.features[0], self.bundle, width, rate)
            self.assertEqual(len({r['text'] for r in results}), width)
            self.assertEqual(results, sorted(results, key=lambda r: -r['score']))
            for r in results:
                self.assertEqual(r['length'], len(r['tokens']))
                self.assertTrue(all(i >= 4 for i in r['tokens']))
        self.assertEqual(len(_unique([(0., (5, 24, 4)), (1., (5, 24))], self.bundle[1], 3)), 1)

    @torch.no_grad()
    def test_cache_after_fork_and_reorder(self):
        model, vocab, _ = self.bundle
        features = self.features[0]
        cache = _Incremental(model, features)
        paths = [[]]
        for parents, tokens in [([0], [1]), ([0, 0], [5, 10]), ([1, 0, 1], [30, 25, 41])]:
            paths = [paths[p] + [t] for p, t in zip(parents, tokens)]
            y = model.embedder(torch.nn.functional.one_hot(torch.tensor(paths), len(vocab)).float())
            logits = model.decoder.attdecoder(inputs=features.expand(len(paths), -1, -1), labels=y)
            expected = logits[:, -1].log_softmax(-1).numpy()
            np.testing.assert_allclose(cache.step(np.array(tokens), np.array(parents)),
                                       expected, rtol=1e-5, atol=2e-5)

    @torch.no_grad()
    def test_repeat_ctc_prefix(self):
        model, vocab, _ = self.bundle
        search = SearchSequence(model, len(vocab))
        probs = search._init_ctc(self.features[0][:, :12])[0].numpy()
        prob = probs[1:].astype(np.float64)
        b = np.ones((1, len(prob)+1))
        b[0, 1:] = prob[:, 3].cumprod()
        n = np.zeros_like(b)
        prefix = '1'
        last = np.array([1])
        for token in (5, 5, 7, 6):
            reference = ctc_label_scores(prefix, len(vocab), probs, len(prob),
                                         search.y_n[0], search.y_b[0], sos_id=1,
                                         eos_id=2, pad_id=0, blank_id=3)
            np.testing.assert_allclose(_ctc_scores(prob, b, n, last)[0, 2:],
                                       reference[2:], atol=1e-10, rtol=1e-12)
            child = np.array([token])
            b, n = _advance(prob, b, n, last, np.array([0]), child)
            prefix += f' {token}'
            last = child

    def test_reject_invalid(self):
        for width, rate in ((0, .6), (5, 0.), (3, 1.), (100, .6)):
            with self.assertRaises(ValueError):
                decode_nbest(self.features[0], self.bundle, width, rate)
        with self.assertRaises(ValueError):
            decode_nbest(self.features[0], self.bundle, 3, legacy=True)
        with self.assertRaises(ValueError):
            decode_nbest(self.features[0][:, :0], self.bundle)
