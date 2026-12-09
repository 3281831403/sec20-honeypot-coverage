"""Decoy placement table.

The site is split into up to 64 numbered subnets and the placement answer is
a single bit per subnet ("put a decoy here" / "leave it bare").  The learned
table is therefore a bitmap: bit ``s`` is 1 exactly when subnet ``s`` gets a
decoy.  Packed big-endian it costs one byte per eight subnets -- 8 bytes for
the full 64-subnet site -- and the on-disk form adds a short magic prefix,
staying comfortably inside the 16-byte table ceiling.

``fit`` estimates each subnet's signal from the (noisy) labelled samples by
majority vote.  The label noise is symmetric and well below 0.5, so the
majority recovers the stable per-subnet ground truth; the resulting bitmap is
the Bayes-optimal fixed placement under the weighted F1 scoring used by the
acceptance harness.
"""

from __future__ import annotations

#: Magic prefix identifying a serialized decoy table.
_MAGIC = b"HP0"


def fit(samples):
    """Learn the per-subnet decoy bitmap from labelled observations.

    Each sample is ``{"subnet": int, "target": 0|1}`` where ``target`` is a
    noisy observation of whether the subnet carries the signal a decoy should
    watch.  A majority vote per subnet keeps the placement stable against the
    label flips in the workload.
    """
    positives = {}
    totals = {}
    max_subnet = -1

    for sample in samples:
        subnet = int(sample["subnet"])
        label = 1 if int(sample["target"]) == 1 else 0

        totals[subnet] = totals.get(subnet, 0) + 1
        if label == 1:
            positives[subnet] = positives.get(subnet, 0) + 1
        if subnet > max_subnet:
            max_subnet = subnet

    mask = 0
    for subnet, total in totals.items():
        # Strict majority; a dead tie keeps the subnet bare (bit 0).
        if positives.get(subnet, 0) * 2 > total:
            mask |= 1 << subnet

    return {
        "mask": mask,
        "space": max_subnet + 1 if max_subnet >= 0 else 0,
    }


def score(model, queries):
    """Return one 0/1 placement decision per query subnet."""
    mask = int(model.get("mask", 0))
    return [1 if ((mask >> int(query["subnet"])) & 1) else 0 for query in queries]


def serialize(model):
    """Pack the bitmap into the compact on-disk table (``<= 16`` bytes)."""
    mask = int(model["mask"])
    # Width just enough to hold every set bit; a zero mask still occupies one
    # payload byte so the table is non-empty and self-describing.
    nbytes = max(1, (mask.bit_length() + 7) // 8)
    payload = mask.to_bytes(nbytes, byteorder="big", signed=False)
    return _MAGIC + payload


def deserialize(data):
    """Restore a model from :func:`serialize` bytes."""
    raw = bytes(data)
    if not raw.startswith(_MAGIC):
        raise ValueError("bad decoy table magic")
    payload = raw[len(_MAGIC):]
    mask = int.from_bytes(payload, byteorder="big", signed=False) if payload else 0
    return {"mask": mask, "space": 0}
