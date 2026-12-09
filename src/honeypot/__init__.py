"""Decoy placement (current build).

Decoys are placed on the first sixteen subnets, which is what the first site
needed.  The table is a byte, but the later subnets get no cover at all.
"""

from __future__ import annotations

_MAGIC = b"HP0"
_PREFIX = 16


def fit(samples):
    space = 1
    for sample in samples:
        space = max(space, int(sample["subnet"]) + 1)
    return {"space": space}


def score(model, queries):
    return [1 if int(q["subnet"]) < _PREFIX else 0 for q in queries]


def serialize(model):
    return _MAGIC + b"\x00"


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("bad decoy table")
    return {"space": 0}
