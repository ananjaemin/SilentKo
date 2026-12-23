import contextlib
import io
import json
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
from beam_eval import evaluate, _partition, _score, _summary


class BeamEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(speaker=f'private-{i//50}', text=f'안 돼 {i}개',
                          split='dev' if i < 150 else 'check', x=torch.tensor([[i]]))
                     for i in range(300)]

    def test_grid_and_holdout(self):
        calls = []
        def fake(x, bundle, width, rate, legacy=None):
            i = x.item()
            calls.append((i, width, rate, legacy))
            text = f'안 돼 {i}개'
            if legacy is False:
                return [dict(text=text, score=2)]
            if (width, rate) == (3, .4):
                # The best development setting need not win on the check set.
                return [dict(text=text if i<150 else '네', score=2)]
            if width == 5:
                return [dict(text='네', score=3)]
            return [dict(text=text, score=1), dict(text=text[:-1], score=2)]

        with patch.dict(sys.modules, beam_decoder=SimpleNamespace(decode_nbest=fake)), \
                contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(self.rows, None, 'cpu')
        self.assertEqual(result['widths'], [1,3])
        self.assertEqual(result['selected'], 'w3_r0.4')
        self.assertEqual(result['screen']['w1_r0.6']['oracle_cer'], 0)
        self.assertEqual(result['check']['w1_r0.6']['n'], 150)
        self.assertEqual(result['check']['w1_r0.6_fixed']['cer'], 0)
        self.assertEqual(len(calls), 7*150+30+3*150)
        self.assertEqual(len(set(calls)), len(calls))
        self.assertTrue(all(i<150 for i,_,_,_ in calls[:-450]))
        self.assertEqual({(w,r,v) for i,w,r,v in calls if i>=150},
                         {(1,.6,None),(3,.4,None),(1,.6,False)})
        self.assertFalse(result['meets_gate'])
        output = json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertNotIn('private-', output)
        self.assertNotIn('안 돼', output)

    def test_leakage(self):
        for change in [dict(text='안돼 0개'), dict(speaker='private-0'), dict(text='안돼 151개')]:
            rows = self.rows.copy()
            rows[150] = dict(rows[150], **change)
            with self.assertRaises(ValueError):
                _partition(rows)

    def test_empty_duplicate_and_markers(self):
        a = _score('안 돼 두 개', [dict(text='돼',score=1)]*5, .1)
        b = _score('갑니다', [], .5)
        c = _score('갑니다', [dict(text='못 갑니다 세 개',score=1)], .2)
        summary = _summary([a,b,c])
        self.assertEqual(summary['candidate_counts'], {'0':1, '1':2})
        self.assertEqual(summary['p95_seconds'], .5)
        for audit in summary['audit'].values():
            self.assertEqual(audit, dict(positive_rows=1,error_rows=2,spurious_rows=1))
