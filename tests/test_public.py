"""Public acceptance tests for sec20-honeypot-coverage.

Every case restores the shipped table from its bytes and only then scores, so
the byte ceiling and the quality floor are both checked in the same run.
"""

from __future__ import annotations

import random

import honeypot as mod

QUALITY_MIN = 0.85
SIZE_MAX = 16


def _target(subnet, space):
    if space <= 8:
        return 1
    return 1 if (subnet * 13) % 7 < 3 else 0


def make_workload(seed, dist=0, n_samples=None, n_queries=None, space=None):
    if space is None:
        space = 64
    if n_samples is None:
        n_samples = 2200
    if n_queries is None:
        n_queries = 900
    flip = (0.05, 0.08, 0.06, 0.07)[dist % 4]
    rng = random.Random(seed)

    def draw():
        subnet = rng.randrange(space)
        label = _target(subnet, space)
        if rng.random() < flip:
            label = 1 - label
        return subnet, label

    samples = []
    for _ in range(n_samples):
        subnet, label = draw()
        samples.append({"subnet": subnet, "target": label})
    queries = []
    truth = []
    for _ in range(n_queries):
        subnet, label = draw()
        queries.append({"subnet": subnet})
        truth.append(label)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth, queries):
    tp = fp = fn = 0.0
    for pred, want, query in zip(preds, truth, queries):
        weight = 1.0 + (int(query["subnet"]) % 3)
        if pred and want:
            tp += weight
        elif pred and not want:
            fp += weight
        elif want and not pred:
            fn += weight
    if tp == 0.0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)



def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(module, seed, **kw):
    work = make_workload(seed, **kw)
    model = module.fit(work["samples"])
    data = module.serialize(model)
    assert isinstance(data, (bytes, bytearray)), "serialize must return bytes"
    assert len(data) > 0
    restored = module.deserialize(bytes(data))
    before = module.score(model, work["queries"])
    preds = module.score(restored, work["queries"])
    assert preds == before, "the restored table must behave the same"
    _check_shape(preds, work["queries"])
    return quality_of(preds, work["truth"], work["queries"]), len(data)


def _assert_balanced(seed, **kw):
    quality, size = measure(mod, seed, **kw)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX

def test_mixed_subnet_range():
    _assert_balanced(141, dist=0, space=56)

def test_noisy_subnet_range():
    _assert_balanced(142, dist=1, space=64)

def test_dense_subnet_range():
    _assert_balanced(143, dist=2, space=60)

def test_wide_subnet_range():
    _assert_balanced(144, dist=3, space=64, n_samples=3000, n_queries=1200)

def test_decoy_table_is_stable():
    first = measure(mod, 145, dist=1, space=64)
    second = measure(mod, 145, dist=1, space=64)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX
