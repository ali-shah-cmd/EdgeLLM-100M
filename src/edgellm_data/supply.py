# ----------------------------------------------------------------------------------------------
# File: src/edgellm_data/supply.py
# What it is for: the arithmetic of the supply check: from a sample of documents, can a source
# fill its share of every stage? Fills stages backward (s3, s2, then s1).
# Used by: tools/supply_check.py and its test (tools/test_supply.py).
# ----------------------------------------------------------------------------------------------
"""Supply math for the supply check: how much of the plan each source can fill.

Kept documents are grouped by the set of stages they may go to
(config.eligible_stages). Stages are then filled backward (config.FILL_ORDER:
s3, then s2, then s1). When a stage picks documents, those that have this stage
as their top choice go first, so s2 takes the 2,048-4,095 band before it
touches the 4,096+ documents that s3 left over.

All work is in expected tokens: a stage takes a FRACTION of the documents of a
group. Later the router picks that fraction with a hash of the document id.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config as C


# A group of sampled documents that may go to the same set of stages, with how many tokens each
# stage could take from them.
@dataclass
class Pool:
    reader: str
    stages: tuple[str, ...]  # eligible stages in fill order
    docs: float  # documents in the pool (scaled to the whole dataset)
    usable: dict[str, float]  # tokens each stage could take from ALL docs of the pool


# The result of filling the stages: what each stage needs, what it got, and which fraction of
# each pool went where.
@dataclass
class Allocation:
    need: dict[str, float]
    assigned: dict[str, float]
    fractions: list[dict[str, float]]  # per pool: fraction of its docs sent to each stage
    unused: list[float]  # per pool: fraction of its docs no stage used

    # How many tokens a stage is missing (0 if it is full).
    def shortfall(self, stage: str) -> float:
        return max(0.0, self.need[stage] - self.assigned[stage])


# Sorts sampled documents (given by their token counts) into pools by the stages they may go to.
# `scale` turns sample counts into whole-dataset counts.
def build_pools(src: C.Source, reader: str, kept_tokens: list[int], scale: float = 1.0) -> list[Pool]:
    """Group kept documents (given by token count) into pools by eligible stages."""
    pools: dict[tuple[str, ...], Pool] = {}
    for n in kept_tokens:
        st = tuple(C.eligible_stages(src, n))
        if not st:
            continue
        p = pools.setdefault(st, Pool(reader, st, 0.0, {s: 0.0 for s in C.STAGE_ORDER}))
        p.docs += scale
        for s in st:
            p.usable[s] += scale * C.usable_tokens(s, n)
    return sorted(pools.values(), key=lambda p: (p.reader, p.stages))


# Fills the stages backward (s3 first, then s2, then s1) from the pools, giving each stage the
# documents that fit it best first. Returns an Allocation.
def allocate(src: C.Source, pools: list[Pool]) -> Allocation:
    remaining = [1.0] * len(pools)
    fractions = [{s: 0.0 for s in C.STAGE_ORDER} for _ in pools]
    need = {s: C.source_tokens(src, s) for s in C.STAGE_ORDER}
    assigned = {s: 0.0 for s in C.STAGE_ORDER}
    for st in C.FILL_ORDER:
        cands = [i for i, p in enumerate(pools)
                 if st in p.stages and remaining[i] > 1e-12 and p.usable[st] > 0]
        # documents whose top choice is this stage go first
        cands.sort(key=lambda i: 0 if pools[i].stages[0] == st else 1)
        left = need[st]
        for i in cands:
            if left <= 1e-9:
                break
            avail = remaining[i] * pools[i].usable[st]
            take = min(left, avail)
            frac = take / pools[i].usable[st]
            remaining[i] -= frac
            fractions[i][st] += frac
            assigned[st] += take
            left -= take
    return Allocation(need, assigned, fractions, [max(0.0, r) for r in remaining])