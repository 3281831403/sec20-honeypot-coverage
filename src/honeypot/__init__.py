"""Decoy placement across the whole subnet range.

Each subnet gets one bit: place a decoy there or not.  ``fit`` denoises the
field observations per subnet with a majority vote (every subnet is sampled
many times, so 5-8% label flips wash out), then the whole 64-bit table is
packed into eight bytes.  Total payload stays well under the 16-byte budget,
and round-tripping through serialize/deserialize preserves every bit.
"""

from __future__ import annotations

_MAGIC = b"HP1"
_BYTES = 8  # 8 bytes * 8 bits = 64 subnets, one bit each
_MAX_SPACE = _BYTES * 8
_HEADER = len(_MAGIC) + 1  # magic + one space byte -> 12 bytes total


def fit(samples):
    space = 1
    ones = {}
    zeros = {}
    for sample in samples:
        subnet = int(sample["subnet"])
        if subnet < 0 or subnet >= _MAX_SPACE:
            raise ValueError("subnet out of table range: %d" % subnet)
        space = max(space, subnet + 1)
        if int(sample["target"]):
            ones[subnet] = ones.get(subnet, 0) + 1
        else:
            zeros[subnet] = zeros.get(subnet, 0) + 1

    # Per-subnet majority vote; an unseen or tied subnet stays uncovered.
    mask = 0
    for subnet in range(space):
        if ones.get(subnet, 0) > zeros.get(subnet, 0):
            mask |= 1 << subnet
    return {"space": space, "mask": mask}


def score(model, queries):
    mask = model.get("mask", 0)
    space = model.get("space", 0)
    preds = []
    for query in queries:
        subnet = int(query["subnet"])
        if 0 <= subnet < space:
            preds.append((mask >> subnet) & 1)
        else:
            preds.append(0)
    return preds


def serialize(model):
    space = int(model["space"])
    if not 1 <= space <= _MAX_SPACE:
        raise ValueError("bad space: %d" % space)
    mask = int(model.get("mask", 0))
    if not 0 <= mask < (1 << _MAX_SPACE):
        raise ValueError("bad decoy mask")
    return _MAGIC + bytes((space,)) + mask.to_bytes(_BYTES, "big")


def deserialize(data):
    if not isinstance(data, (bytes, bytearray)) or len(data) != _HEADER + _BYTES:
        raise ValueError("bad decoy table")
    if bytes(data[: len(_MAGIC)]) != _MAGIC:
        raise ValueError("bad decoy table")
    space = data[len(_MAGIC)]
    if not 1 <= space <= _MAX_SPACE:
        raise ValueError("bad decoy table")
    mask = int.from_bytes(bytes(data[len(_MAGIC) + 1 :]), "big")
    if mask >> space:
        # Bits beyond the learned space must stay clear.
        raise ValueError("bad decoy table")
    return {"space": space, "mask": mask}
