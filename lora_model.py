"""Rank-4 query/value adapters for the final two OLKAVS visual blocks."""
from collections import defaultdict
from operator import index

import torch
from torch import nn
from torch.nn import functional as F

from lipread import prepare

RANK = 4
ALPHA = 8


class _Adapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        options = dict(device=base.weight.device, dtype=base.weight.dtype, bias=False)
        self.down = nn.Linear(base.in_features, RANK, **options)
        self.up = nn.Linear(RANK, base.out_features, **options)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + (ALPHA / RANK) * self.up(self.down(x))


def _targets(bundle):
    blocks = bundle[0].encoder.back.layers
    if len(blocks) != 12:
        raise ValueError("Expected the 12-block OLKAVS visual encoder")
    for i in range(len(blocks)-2, len(blocks)):
        attention = blocks[i].sequential[1].module.attention
        for name in ("query_proj", "value_proj"):
            yield f"layers.{i}.{name}", getattr(attention, name)


def _weights(bundle):
    weights = {}
    for key, projection in _targets(bundle):
        adapter = projection.linear
        if not isinstance(adapter, _Adapter):
            raise ValueError("Call wrap before accessing LoRA parameters")
        weights[key + ".down"] = adapter.down.weight
        weights[key + ".up"] = adapter.up.weight
    return weights


def wrap(bundle):
    """Attach adapters once and freeze the base, including batch statistics."""
    model = bundle[0]
    model.requires_grad_(False)
    for _, projection in _targets(bundle):
        if not isinstance(projection.linear, _Adapter):
            projection.linear = _Adapter(projection.linear)
    model.eval()
    return [p.requires_grad_(True) for p in _weights(bundle).values()]


@torch.no_grad()
def prefix(bundle, rgb, device):
    """Produce CPU [T,256] immediately before the first adapted block."""
    encoder = bundle[0].encoder
    x = encoder.projection(encoder.front(prepare(rgb).to(device)))
    for block in encoder.back.layers[:-2]:
        x = block(x)
    return x[0].detach().float().cpu()


def suffix(bundle, x, lengths=None):
    """Run the adapted blocks on [B,T,256], omitting right padding exactly.

    The upstream sequential encoder ignores lengths. Even masking attention
    alone would change relative shifts and the convolution at clip boundaries.
    Run each distinct length as a sub-batch, then restore input order.
    """
    if x.ndim != 3 or x.shape[-1] != 256 or min(x.shape[:2]) < 1:
        raise ValueError("Expected nonempty [B,T,256] activations")
    model = bundle[0]
    layers = model.encoder.back.layers

    def apply(inputs):
        return model.medium(layers[-1](layers[-2](inputs)))

    if lengths is None:
        return apply(x)
    if torch.is_tensor(lengths):
        lengths = lengths.tolist()
    if len(lengths) != len(x):
        raise ValueError("Expected one length per clip")
    groups = defaultdict(list)
    for i, length in enumerate(lengths):
        n = index(length)
        if not 1 <= n <= x.size(1):
            raise ValueError("Invalid clip length")
        groups[n].append(i)
    if len(groups) == 1 and x.size(1) in groups:
        return apply(x)
    outputs = [None] * len(x)
    for n, indices in groups.items():
        batch = torch.stack([x[i, :n] for i in indices])
        padded = F.pad(apply(batch), (0, 0, 0, x.size(1) - n))
        for i, row in zip(indices, padded.unbind()):
            outputs[i] = row
    return torch.stack(outputs)


def save(bundle, path):
    """Save only the eight learned matrices, with no base weights or data."""
    state = {k: v.detach().cpu() for k, v in _weights(bundle).items()}
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Non-finite LoRA parameters")
    torch.save(state, path)


def load(bundle, path):
    """Validate the entire checkpoint before changing a fresh or wrapped model."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    shapes = {}
    for key, projection in _targets(bundle):
        layer = projection.linear
        base = layer.base if isinstance(layer, _Adapter) else layer
        shapes[key + ".down"] = (RANK, base.in_features)
        shapes[key + ".up"] = (base.out_features, RANK)
    if not isinstance(state, dict) or set(state) != set(shapes) or any(
        not isinstance(state[k], torch.Tensor) or state[k].shape != shape
        or state[k].dtype != torch.float32 or not torch.isfinite(state[k]).all()
        for k, shape in shapes.items()
    ):
        raise ValueError("Incompatible or non-finite LoRA checkpoint")
    wrap(bundle)
    with torch.no_grad():
        for key, p in _weights(bundle).items():
            p.copy_(state[key])
