"""Public acceptance tests for sec19-sandbox-isolation-syscalls."""

from __future__ import annotations

import random

from sandboxprof import deserialize, fit, score, serialize

QUALITY_MIN = 0.74
SIZE_MAX = 256

FEATURES = 6
FIRST_FEATURES = 3
SECOND_FEATURES = 3
SHIFT = 0.32


def _row(rng, first, second):
    row = []
    for index in range(FEATURES):
        base = rng.random()
        if index < FIRST_FEATURES:
            shift = SHIFT if first else 0.0
        else:
            shift = SHIFT if second else 0.0
        row.append(base * (1.0 - SHIFT) + shift)
    return row


def _event(rng, noise, pos_rate):
    first = 1 if rng.random() < pos_rate else 0
    second = 1 if rng.random() < pos_rate else 0
    row = _row(rng, first, second)
    if rng.random() < noise:
        first = 1 - first
    if rng.random() < noise:
        second = 1 - second
    return {"x": row, "first": first, "second": second}


def make_workload(seed, count=260, probes=220, noise=0.05, pos_rate=0.5, shuffle=False):
    rng = random.Random(seed)
    samples = [_event(rng, noise, pos_rate) for _ in range(count)]
    queries = []
    truth = []
    for _ in range(probes):
        event = _event(rng, noise, pos_rate)
        queries.append(event["x"])
        truth.append({"first": event["first"], "second": event["second"]})
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    first_ok = 0
    second_ok = 0
    tp = fp = fn = 0
    for pred, actual in zip(preds, truth):
        hit = int(pred[0]) == int(actual["first"])
        if hit:
            first_ok += 1
        if int(pred[1]) == int(actual["second"]):
            second_ok += 1
        if int(pred[0]) == 1 and int(actual["first"]) == 1:
            tp += 1
        elif int(pred[0]) == 1:
            fp += 1
        elif int(actual["first"]) == 1:
            fn += 1
    total = len(truth)
    first_rate = first_ok / total
    second_rate = second_ok / total
    return 2.0 * first_rate * second_rate / (first_rate + second_rate)


def check_output(preds, queries):
    assert len(preds) == len(queries)
    for pred in preds:
        assert len(pred) == 2
        assert int(pred[0]) in (0, 1)
        assert int(pred[1]) in (0, 1)


def measure(seed, **options):
    workload = make_workload(seed, **options)
    model = fit(workload["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload, restored, workload


def assert_balanced(seed, **options):
    quality, size, _, _, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


def test_small_scale_correctness():
    assert_balanced(seed=121, count=260, probes=220)


def test_repeatable_output():
    first = measure(seed=222, count=280, probes=200)
    second = measure(seed=222, count=280, probes=200)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(seed=222, count=280, probes=200)


def test_boundary_sample_count():
    assert_balanced(seed=323, count=190, probes=170)


def test_tradeoff_under_load():
    assert_balanced(seed=424, count=600, probes=320)


def test_roundtrip_preserves_scores():
    workload = make_workload(seed=525, count=320, probes=220)
    model = fit(workload["samples"])
    payload = serialize(model)
    first = score(deserialize(payload), workload["queries"])
    second = score(deserialize(payload), workload["queries"])
    assert first == second
    check_output(first, workload["queries"])
    quality = quality_of(first, workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(payload) <= SIZE_MAX
