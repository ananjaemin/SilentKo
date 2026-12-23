"""Hybrid search for one OLKAVS clip, with a CPU CTC prefix scorer.

The caller moves the decoder, embedder and features to the same device.
Scores are unnormalized search scores, not calibrated confidences.
"""
import numpy as np
import torch
from torch.nn import functional as F

from lipread import grp2char

SOS, EOS, BLANK = 1, 2, 3


def _ctc_scores(prob, blank, nonblank, last):
    # State column 0 is the empty alignment before frame one. For each
    # extension, sum its first entry probability over all possible frames.
    total = blank + nonblank
    psi = total[:, :-1] @ prob
    psi[np.arange(len(last)), last] = (blank[:, :-1] * prob[:, last].T).sum(axis=1)
    psi[:, EOS] = total[:, -1]
    return np.log(psi + 1e-300)


def _advance(prob, blank, nonblank, last, parents, tokens):
    # Propagate only retained children, including repeat-label gating.
    previous = blank[parents, :-1] + nonblank[parents, :-1]
    repeat = last[parents] == tokens
    previous[repeat] = blank[parents[repeat], :-1]
    entering = np.ascontiguousarray(previous.T)
    emissions = np.ascontiguousarray(prob[:, tokens])
    nb = np.zeros((len(prob)+1, len(tokens)), dtype=np.float64)
    b = np.zeros_like(nb)
    for t, pblank in enumerate(prob[:, BLANK]):
        nb[t+1] = (nb[t] + entering[t]) * emissions[t]
        b[t+1] = (b[t] + nb[t]) * pblank
    return b.T, nb.T


def _heads(x, attention):
    return x.reshape(x.shape[0], x.shape[1], attention.num_heads, -1).transpose(1, 2)


def _attend(attention, q, k, v):
    y = F.scaled_dot_product_attention(_heads(q, attention), k, v)
    return attention.out_proj(y.transpose(1, 2).reshape(q.shape))


class _Incremental:
    """Current-token equivalent of this frozen post-norm TransformerDecoder."""

    def __init__(self, model, features):
        self.network = model.decoder.attdecoder
        self.layers = self.network.decoder.layers
        self.embeddings = model.embedder.weight.T + model.embedder.bias
        self.cross = []
        self.history = [None] * len(self.layers)
        for layer in self.layers:
            if layer.norm_first or layer.training:
                raise ValueError("Expected an eval-mode post-norm decoder")
            a = layer.multihead_attn
            kv = F.linear(features, a.in_proj_weight[a.embed_dim:], a.in_proj_bias[a.embed_dim:])
            self.cross.append(tuple(_heads(t, a) for t in kv.chunk(2, dim=-1)))

    def step(self, last, parents):
        indices = torch.as_tensor(last, device=self.embeddings.device)
        gather = torch.as_tensor(parents, device=indices.device)
        x = self.embeddings.index_select(0, indices).unsqueeze(1)
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            q, k, v = F.linear(x, a.in_proj_weight, a.in_proj_bias).chunk(3, dim=-1)
            pair = torch.stack((_heads(k, a), _heads(v, a)), dim=1)
            if self.history[i] is not None:
                past = self.history[i].index_select(0, gather)
                pair = torch.cat((past, pair), dim=3)
            self.history[i] = pair
            x = layer.norm1(x + _attend(a, q, *pair.unbind(1)))
            a = layer.multihead_attn
            q = F.linear(x, a.in_proj_weight[:a.embed_dim], a.in_proj_bias[:a.embed_dim])
            x = layer.norm2(x + _attend(a, q, *self.cross[i]))
            x = layer.norm3(x + layer.linear2(layer.activation(layer.linear1(x))))
        if self.network.decoder.norm is not None:
            x = self.network.decoder.norm(x)
        return self.network.fc(x[:, 0]).log_softmax(-1).cpu().numpy()


def _unique(completed, vocab, width):
    seen, output = set(), []
    for score, seq in sorted(completed, key=lambda item: -item[0]):
        tokens = [int(i) for i in seq if i > BLANK]
        text = grp2char("".join(vocab[i] for i in tokens)).strip()
        if text not in seen:
            seen.add(text)
            output.append(dict(text=text, score=float(score), tokens=tokens, length=len(tokens)))
            if len(output) == width:
                break
    return output


@torch.inference_mode()
def decode_nbest(features, bundle, width=1, rate=.6, *, legacy=None):
    """Return up to width distinct scored strings, ordered by descending score.

    Width-one compatibility retains the unknown symbol in search and explicitly
    emits the extra active token from upstream's EOS overwrite. For a controlled
    comparison of beam widths, use legacy=False for every width. This keeps
    blank alignment-only and never extends a completed hypothesis.
    """
    model, vocab, cfg = bundle
    if not isinstance(width, int) or not 1 <= width <= len(vocab)-4 or not 0 < rate < 1:
        raise ValueError("Invalid hybrid width or CTC rate")
    if features.ndim != 3 or features.shape[0] != 1 or features.shape[2] != 256 or not features.shape[1]:
        raise ValueError("Expected one nonempty clip [1,T,256]")
    if legacy is None:
        legacy = width == 1
    if legacy and width != 1:
        raise ValueError("Legacy compatibility only applies to width one")
    prob = model.decoder.ctcdecoder(features)[0].softmax(-1).cpu().numpy().astype(np.float64)
    if not np.isfinite(prob).all():
        raise ValueError("Invalid CTC probabilities")
    attention = _Incremental(model, features)
    blank = np.ones((1, len(prob)+1), dtype=np.float64)
    blank[0, 1:] = np.cumprod(prob[:, BLANK])
    nonblank = np.zeros_like(blank)
    last, parents, paths = np.array([SOS]), np.array([0]), [()]
    att_sum = np.zeros(1)
    finals, recent = [], []
    floor = BLANK if legacy else BLANK+1
    for step in range(1, cfg['max_len']):
        att = attention.step(last, parents) + att_sum[:, None]
        ctc = _ctc_scores(prob, blank, nonblank, last)
        scores = rate * ctc + (1-rate) * att
        if not np.isfinite(scores).all():
            raise ValueError("Invalid search score")
        top = np.argsort(-scores[:, floor:].ravel(), kind='stable')[:width]
        parents, tokens = np.divmod(top, len(vocab)-floor)
        tokens += floor
        recent.append(scores[:, EOS].max())
        for seq, score in zip(paths, scores[:, EOS]):
            finals.append((score, seq + (tokens[0],) if legacy else seq))
        best_live = scores[parents[0], tokens[0]]
        if max(best_live, max(recent[-cfg['EndDetect_M']:])) - max(recent) < cfg['EndDetect_D']:
            break
        paths = [paths[p] + (t,) for p, t in zip(parents, tokens)]
        att_sum = att[parents, tokens]
        blank, nonblank = _advance(prob, blank, nonblank, last, parents, tokens)
        last = tokens
    if legacy:
        # Upstream slices off the current step at its final length limit.
        finals[-1] = (finals[-1][0], finals[-1][1][:-1])
    return _unique(finals, vocab, width)
