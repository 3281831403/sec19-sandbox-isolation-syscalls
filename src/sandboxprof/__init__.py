"""Adaptive profile table for sandbox decisions."""

from __future__ import annotations

import math
import struct

_MAGIC = b"S19V"
_MIN_BINS = 8
_MAX_BINS = 512


def _bucket(value, bins):
    index = int(float(value) * bins)
    if index < 0:
        return 0
    if index >= bins:
        return bins - 1
    return index


def _logit(rate):
    if rate < 0.004:
        rate = 0.004
    if rate > 0.996:
        rate = 0.996
    return math.log(rate / (1.0 - rate))


def _accuracy_cut(scores, labels):
    pairs = sorted(zip(scores, labels))
    total = len(pairs)
    total_pos = sum(labels)
    total_neg = total - total_pos
    tp, fp, fn, tn = total_pos, total_neg, 0, 0
    best = (tp + tn) / float(total)
    best_cut = pairs[0][0] - 1.0
    for index in range(total):
        if index == 0 or pairs[index][0] != pairs[index - 1][0]:
            value = (tp + tn) / float(total)
            if value > best + 1e-12:
                best = value
                best_cut = pairs[index][0]
        if pairs[index][1]:
            tp -= 1
            fn += 1
        else:
            fp -= 1
            tn += 1
    return best_cut


def _table(samples, dim, key, bins):
    positive = [[0] * bins for _ in range(dim)]
    negative = [[0] * bins for _ in range(dim)]
    labels = []
    for item in samples:
        label = 1 if int(item[key]) else 0
        labels.append(label)
        for index, value in enumerate(item["x"]):
            bucket = _bucket(value, bins)
            if label:
                positive[index][bucket] += 1
            else:
                negative[index][bucket] += 1
    table = []
    for index in range(dim):
        row = []
        for bucket in range(bins):
            hits = positive[index][bucket]
            seen = hits + negative[index][bucket]
            row.append(int(round(255.0 * (hits + 1.0) / (seen + 2.0))))
        table.append(row)
    return table, labels


def _scores(samples, table, dim, bins):
    out = []
    for item in samples:
        total = 0.0
        for index, value in enumerate(item["x"]):
            total += _logit(table[index][_bucket(value, bins)] / 255.0)
        out.append(total / dim)
    return out


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    dim = len(samples[0]["x"])
    bins = len(samples) // 7
    if bins < _MIN_BINS:
        bins = _MIN_BINS
    if bins > _MAX_BINS:
        bins = _MAX_BINS
    first, first_labels = _table(samples, dim, "first", bins)
    second, second_labels = _table(samples, dim, "second", bins)
    first_cut = _accuracy_cut(_scores(samples, first, dim, bins), first_labels)
    second_cut = _accuracy_cut(_scores(samples, second, dim, bins), second_labels)
    return {
        "first": first,
        "second": second,
        "dim": dim,
        "bins": bins,
        "first_cut": first_cut,
        "second_cut": second_cut,
    }


def score(model, queries):
    dim = model["dim"]
    bins = model["bins"]
    out = []
    for query in queries:
        features = [float(value) for value in query]
        if len(features) != dim:
            raise ValueError("query dimension mismatch")
        row = []
        for table, cut in (
            (model["first"], model["first_cut"]),
            (model["second"], model["second_cut"]),
        ):
            total = 0.0
            for index, value in enumerate(features):
                total += _logit(table[index][_bucket(value, bins)] / 255.0)
            row.append(1 if total / dim >= cut else 0)
        out.append(row)
    return out


def serialize(model):
    dim = model["dim"]
    bins = model["bins"]
    header = _MAGIC + struct.pack(
        "<BHhh",
        dim,
        bins,
        int(round(model["first_cut"] * 256.0)),
        int(round(model["second_cut"] * 256.0)),
    )
    body = bytes(value for row in model["first"] for value in row)
    body += bytes(value for row in model["second"] for value in row)
    return header + body


def deserialize(data):
    if len(data) < 11 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    dim, bins, first_raw, second_raw = struct.unpack("<BHhh", data[4:11])
    if dim == 0 or bins < _MIN_BINS:
        raise ValueError("bad payload shape")
    if len(data) != 11 + 2 * dim * bins:
        raise ValueError("bad payload length")
    span = dim * bins
    first = []
    second = []
    for index in range(dim):
        start = 11 + index * bins
        first.append(list(data[start:start + bins]))
        start += span
        second.append(list(data[start:start + bins]))
    return {
        "first": first,
        "second": second,
        "dim": dim,
        "bins": bins,
        "first_cut": first_raw / 256.0,
        "second_cut": second_raw / 256.0,
    }
