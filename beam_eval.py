"""Hybrid search comparison with speaker-disjoint development and check sets."""
from collections import Counter, defaultdict
import math
import random
import re
import time

import torch
from metrics import distance

BASE = (1, .6)
FIXED = (1, .6, False)
SEED = 538
# Lexical checks only. Spoken numbers need a unit to avoid counting 일 as one.
_MARKERS = {
    'negation': re.compile(r'(?<!\S)(?:안|못)(?=\s|$|해|하|되|돼)|않|없|아니|아닌|말아|마세요|금지'),
    'numbers': re.compile(
        r'\d+|(?<!\S)(?:[영공일이삼사오육칠팔구십백천만억조]+|하나|한|둘|두|셋|세|넷|네|다섯|여섯|일곱|여덟|아홉|열|스물)'
        r'(?=\s*(?:개|명|시|분|초|년|월|일|번|원|만\s*원|킬로|미터|퍼센트|살|장|대|건|회|시간|점|배|마리|달))')
}


def _partition(rows):
    groups = {'dev': defaultdict(list), 'check': defaultdict(list)}
    seen_speaker, seen_prompt = {}, {}
    for row in rows:
        split, speaker = row['split'], row['speaker']
        key = ''.join(row['text'].split())
        if split not in groups or not key or not speaker:
            raise ValueError('Missing or invalid evaluation field')
        if seen_speaker.setdefault(speaker, split) != split:
            raise ValueError('Speaker leakage')
        if seen_prompt.setdefault(key, split) != split:
            raise ValueError('Sentence leakage')
        groups[split][speaker].append(row)
    rng = random.Random(SEED)
    result = {}
    for split, speakers in groups.items():
        if len(speakers) != 3:
            raise ValueError('Expected three speakers per split')
        ordered = []
        for speaker in sorted(speakers):
            data = list(speakers[speaker])
            if len(data) != 50 or len({''.join(r['text'].split()) for r in data}) != 50:
                raise ValueError('Expected 50 distinct sentences per speaker')
            rng.shuffle(data)
            ordered.append(data)
        # The first 30 rows include ten per speaker.
        result[split] = [r for triple in zip(*ordered) for r in triple]
    return result


def _score(ref, candidates, seconds):
    # Rank and deduplicate before inspecting the reference.
    texts = list(dict.fromkeys(c['text'] for c in sorted(
        candidates, key=lambda c: c['score'], reverse=True)))[:5]
    pred = texts[0] if texts else ''
    edits = distance(ref, pred)
    best = min([edits] + [distance(ref, text) for text in texts[1:]])
    result = dict(chars=len(ref), edits=edits, oracle_edits=best, exact=int(not edits),
                  oracle_exact=int(not best), seconds=seconds, candidates=len(texts))
    for name, regex in _MARKERS.items():
        expected, actual = regex.findall(ref), regex.findall(pred)
        result[name] = (bool(expected), expected != actual, not expected and bool(actual))
    return result


def _summary(scores):
    n = len(scores)
    totals = {k: sum(r[k] for r in scores) for k in
              ('chars', 'edits', 'oracle_edits', 'exact', 'oracle_exact', 'seconds')}
    audit = {}
    for name in _MARKERS:
        present, errors, inserted = zip(*(r[name] for r in scores))
        audit[name] = dict(positive_rows=sum(present), error_rows=sum(errors),
                           spurious_rows=sum(inserted))
    durations = sorted(r['seconds'] for r in scores)
    return dict(totals, n=n, cer=totals['edits']/totals['chars'],
                oracle_cer=totals['oracle_edits']/totals['chars'],
                mean_seconds=totals['seconds']/n, p95_seconds=durations[math.ceil(.95*n)-1],
                candidate_counts=dict(sorted(Counter(str(r['candidates']) for r in scores).items())),
                audit=audit)


def _key(config):
    return f'w{config[0]}_r{config[1]:.1f}' + ('_fixed' if config == FIXED else '')


@torch.inference_mode()
def evaluate(rows, bundle, device):
    """Evaluate the predetermined screen, development grid and held-out pair."""
    from beam_decoder import decode_nbest

    parts = _partition(rows)
    cache = {}
    start = time.perf_counter()

    def trial(stage, config):
        width, rate = config[:2]
        data = parts['check'] if stage == 'check' else parts['dev']
        if stage == 'screen':
            data = data[:30]
        results = []
        for index, row in enumerate(data):
            key = (id(row), config)
            if key not in cache:
                features = row['x'].unsqueeze(0).to(device)
                if features.is_cuda:
                    torch.cuda.synchronize(features.device)
                before = time.perf_counter()
                options = {'legacy': False} if config == FIXED else {}
                candidates = decode_nbest(features, bundle, width=width, rate=rate, **options)
                if features.is_cuda:
                    torch.cuda.synchronize(features.device)
                seconds = time.perf_counter()-before
                cache[key] = _score(row['text'], candidates, seconds)
            results.append(cache[key])
            if (index+1) % 30 == 0:
                print(stage, _key(config), index+1, '/', len(data), flush=True)
        scores = _summary(results)
        scores['by_speaker'] = {str(i+1): _summary(results[i::3]) for i in range(3)}
        scores['macro_cer'] = sum(s['cer'] for s in scores['by_speaker'].values())/3
        print(stage, _key(config), 'CER', round(scores['cer'], 5),
              'oracle', round(scores['oracle_cer'], 5), flush=True)
        return scores

    screen = {c: trial('screen', c) for c in (BASE, (3,.6), (5,.6), FIXED)}
    # Exclude the fixed-width diagnostic from all model selection.
    def rank(table, c):
        return table[c]['cer'], c[0], abs(c[1]-.6), c[1]

    widths = [c[0] for c in sorted(set(screen)-{FIXED}, key=lambda c: rank(screen, c))[:2]]
    grid = {(w, rate) for w in widths for rate in (.4, .6, .8)} | {BASE, FIXED}
    dev = {c: trial('dev', c) for c in sorted(grid)}
    selected = min(grid - {BASE, FIXED}, key=lambda c: rank(dev, c))
    print('locked alternative', _key(selected), flush=True)
    baseline, alternative = trial('check', BASE), trial('check', selected)
    fixed = trial('check', FIXED)
    delta = 100*(baseline['cer']-alternative['cer'])
    improved = sum(alternative['by_speaker'][k]['cer'] < s['cer']
                   for k, s in baseline['by_speaker'].items())
    covered = all(v['positive_rows'] for v in baseline['audit'].values())
    no_regression = all(alternative['audit'][k]['error_rows'] <= v['error_rows']
                        for k, v in baseline['audit'].items())
    return dict(seed=SEED, device=str(device), baseline=_key(BASE), selected=_key(selected),
                diagnostic=_key(FIXED), screen={_key(k): v for k, v in screen.items()}, widths=widths,
                dev={_key(k): v for k, v in dev.items()},
                check={_key(BASE): baseline, _key(selected): alternative, _key(FIXED): fixed},
                delta_pp=delta, improved_speakers=improved, audit_covered=covered,
                audit_no_regression=no_regression,
                meets_gate=delta >= 2 and improved >= 2 and covered and no_regression,
                rerank_room_pp=100*(dev[selected]['cer']-dev[selected]['oracle_cer']),
                unique_decodes=len(cache), elapsed_seconds=time.perf_counter()-start)
