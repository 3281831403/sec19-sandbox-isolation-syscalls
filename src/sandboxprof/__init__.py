"""Compact adaptive profile table for sandbox decisions.

The shipped configuration has a hard 256-byte budget and must stay accurate at
both trajectory counts (~128 and ~1400).  The previous design materialised one
byte per (side, feature, histogram bin) with ``bins ~= count // 7``, so the
payload grew from ~227 B at 128 samples to ~2411 B at 1400.

This module instead learns a tiny *linear discriminant* per decision side:

* For every feature it estimates the class-conditional means of the two
  labels; their difference is the discriminative direction.  In the sandbox
  workload each isolation/compatibility decision is driven by a small group of
  features whose conditional distributions are shifted copies, while the other
  features carry no signal and receive ~zero weight.
* A pooled two-sample t-statistic gates weak features out, so finite-sample
  noise on irrelevant dimensions cannot dilute the score.
* The decision cut is the midpoint of the two training score means (the
  equal-prior LDA boundary), which generalises better than an in-sample
  argmax cut on noisy labels.

The packed form is ``magic + dim + per side (dim signed weight bytes + one
int16 cut)``: ``9 + 2*dim`` bytes, i.e. 21 bytes for the six-feature workload,
independent of the number of trajectories.  Everything is deterministic and the
round-trip through :func:`deserialize` is what :func:`score` consumes.
"""

from __future__ import annotations

import struct

_MAGIC = b"S19V"
_W_SCALE = 128.0   # weight byte: q = round(w * 128), signed int8
_C_SCALE = 256.0   # cut word:    q = round(cut * 256), signed int16
_GATE_T = 3.0      # keep a feature only when |mean-diff| / SE >= this


def _side_parameters(samples, dim, key):
    """Return (weights, cut) for one decision side, fitted from trajectories."""
    values = [[float(v) for v in item["x"]] for item in samples]
    labels = [1 if int(item[key]) else 0 for item in samples]
    count = len(samples)
    pos = [i for i, label in enumerate(labels) if label == 1]
    neg = [i for i, label in enumerate(labels) if label == 0]
    n1, n0 = len(pos), len(neg)

    if n1 == 0 or n0 == 0:
        # Degenerate trajectory set: no contrast can be learned.  Bias the
        # single surviving class so every query is decided as that class.
        return [0.0] * dim, (-1.0 if n1 else 1.0)

    mean1 = [sum(values[i][j] for i in pos) / n1 for j in range(dim)]
    mean0 = [sum(values[i][j] for i in neg) / n0 for j in range(dim)]

    # Pooled within-class variance per feature for a two-sample t gate.
    pooled_var = []
    for j in range(dim):
        sse = 0.0
        for i in pos:
            d = values[i][j] - mean1[j]
            sse += d * d
        for i in neg:
            d = values[i][j] - mean0[j]
            sse += d * d
        pooled_var.append(sse / max(1, count - 2))

    weights = []
    for j in range(dim):
        diff = mean1[j] - mean0[j]
        se = (pooled_var[j] * (1.0 / n1 + 1.0 / n0)) ** 0.5
        if se > 0.0 and count >= 8 and abs(diff) / se < _GATE_T:
            weights.append(0.0)  # feature is not reliably associated
        else:
            weights.append(diff)

    scores = [
        sum(weights[j] * values[i][j] for j in range(dim))
        for i in range(count)
    ]
    score1 = [scores[i] for i in pos]
    score0 = [scores[i] for i in neg]
    cut = 0.5 * (sum(score1) / n1 + sum(score0) / n0)
    return weights, cut


def fit(samples):
    """Fit the compact two-side profile from labelled trajectories."""
    if not samples:
        raise ValueError("samples are required")
    dim = len(samples[0]["x"])
    if dim == 0:
        raise ValueError("empty feature vector")
    for item in samples:
        if len(item["x"]) != dim:
            raise ValueError("inconsistent feature dimension")
    w_first, cut_first = _side_parameters(samples, dim, "first")
    w_second, cut_second = _side_parameters(samples, dim, "second")
    return {
        "dim": dim,
        "w_first": w_first,
        "w_second": w_second,
        "cut_first": cut_first,
        "cut_second": cut_second,
    }


def _pack_weights(weights):
    quantized = []
    for weight in weights:
        q = int(round(weight * _W_SCALE))
        if q > 127:
            q = 127
        elif q < -128:
            q = -128
        quantized.append(q)
    return struct.pack("<" + "b" * len(quantized), *quantized)


def serialize(model):
    """Pack the profile into the fixed-size compact binary config."""
    dim = model["dim"]
    cut_first_q = int(round(model["cut_first"] * _C_SCALE))
    cut_second_q = int(round(model["cut_second"] * _C_SCALE))
    cut_first_q = max(-32768, min(32767, cut_first_q))
    cut_second_q = max(-32768, min(32767, cut_second_q))
    payload = _MAGIC + struct.pack("<B", dim)
    payload += _pack_weights(model["w_first"])
    payload += struct.pack("<h", cut_first_q)
    payload += _pack_weights(model["w_second"])
    payload += struct.pack("<h", cut_second_q)
    return payload


def deserialize(data):
    """Decode a packed config produced by :func:`serialize`."""
    if len(data) < 6 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    dim = data[4]
    if dim == 0:
        raise ValueError("bad payload shape")
    expected = 5 + 2 * dim + 4
    if len(data) != expected:
        raise ValueError("bad payload length")

    offset = 5
    w_first_q = list(struct.unpack("<" + "b" * dim, data[offset:offset + dim]))
    offset += dim
    (cut_first_q,) = struct.unpack("<h", data[offset:offset + 2])
    offset += 2
    w_second_q = list(struct.unpack("<" + "b" * dim, data[offset:offset + dim]))
    offset += dim
    (cut_second_q,) = struct.unpack("<h", data[offset:offset + 2])

    return {
        "dim": dim,
        "w_first": [q / _W_SCALE for q in w_first_q],
        "w_second": [q / _W_SCALE for q in w_second_q],
        "cut_first": cut_first_q / _C_SCALE,
        "cut_second": cut_second_q / _C_SCALE,
    }


def _decide(features, weights, cut):
    score = 0.0
    for index, value in enumerate(features):
        score += weights[index] * float(value)
    return 1 if score >= cut else 0


def score(model, queries):
    """Return ``[[isolation_flag, compatibility_flag], ...]`` per query."""
    dim = model["dim"]
    w_first = model["w_first"]
    w_second = model["w_second"]
    cut_first = model["cut_first"]
    cut_second = model["cut_second"]
    if len(w_first) != dim or len(w_second) != dim:
        raise ValueError("model weight dimension mismatch")
    out = []
    for query in queries:
        features = [float(value) for value in query]
        if len(features) != dim:
            raise ValueError("query dimension mismatch")
        out.append([
            _decide(features, w_first, cut_first),
            _decide(features, w_second, cut_second),
        ])
    return out
