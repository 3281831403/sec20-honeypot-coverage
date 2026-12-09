"""Benchmark the current build at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints measured quality and size next to both
acceptance thresholds, with a verdict per case.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import honeypot as mod

QUALITY_MIN = 0.85
SIZE_MAX = 16

SCALES = {
    "small": [
        {"dist": 0, "kwargs": {"space": 8, "n_samples": 240, "n_queries": 120}},
    ],
    "large": [
        {"dist": 0, "kwargs": {"space": 56, "n_samples": 2200, "n_queries": 900}},
        {"dist": 2, "kwargs": {"space": 64, "n_samples": 2600, "n_queries": 1000}},
        {"dist": 1, "kwargs": {"space": 60, "n_samples": 2400, "n_queries": 950}},
    ],
}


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


def run(scale):
    cases = SCALES[scale]
    print("scale=%s cases=%d" % (scale, len(cases)))
    bad = 0
    for index, case in enumerate(cases):
        dist = case["dist"]
        params = dict(case["kwargs"])
        seed = 7000 + 17 * index
        quality, size = measure(mod, seed, dist=dist, **params)
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        print(
            "  dist=%d space=%s quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                params.get("space", "-"),
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                "ok" if quality_ok and size_ok else "FAIL",
            )
        )
        if not (quality_ok and size_ok):
            bad += 1
    print("  summary: %d/%d cases pass" % (len(cases) - bad, len(cases)))
    return 0 if bad == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
