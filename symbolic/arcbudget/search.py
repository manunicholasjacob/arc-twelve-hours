"""Budgeted program search over the primitive set.

The unit of test-time compute is one *expansion*: applying one primitive to the
whole state (every demonstration input and every test input at once). This is
hardware-independent and exactly reproducible, which is what makes the
accuracy-vs-budget curves in this project meaningful rather than a report on how
fast one particular laptop happened to be.

Search is breadth-first over composition depth, so it is anytime: stopping at any
budget yields the best program found so far.
"""
from __future__ import annotations

import numpy as np
import time
from collections import deque
from dataclasses import dataclass, field

from .core import ghash, valid
from .prims import PRIMS

PRIM_ORDER = list(PRIMS.keys())


class Budget:
    """Counts expansions and enforces a cap, with a wall-clock guard."""

    def __init__(self, cap: int, seconds: float | None = None):
        self.cap = cap
        self.used = 0
        self.t0 = time.perf_counter()
        self.seconds = seconds

    def spend(self, n: int = 1):
        self.used += n

    @property
    def exhausted(self) -> bool:
        if self.used >= self.cap:
            return True
        if self.seconds is not None and (time.perf_counter() - self.t0) > self.seconds:
            return True
        return False

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.t0


@dataclass
class Hit:
    """A program that reproduces every demonstration."""
    program: tuple
    tail: str                 # '', 'colourmap' or 'constant'
    preds: list               # one predicted grid per test input
    cost: int                 # expansions used when it was found


@dataclass
class SearchResult:
    hits: list = field(default_factory=list)
    used: int = 0
    seconds: float = 0.0
    depth_reached: int = 0
    states_seen: int = 0
    stopped: str = "space"    # 'budget' | 'time' | 'space' | 'hits'
    # Progress trajectory: (cost, best_partial_score) each time the best state
    # improves. Label-free, and the whole point of tracking it is that "no hit
    # yet" and "not getting anywhere" are different things — only the second is
    # a reason to stop funding a task.
    progress: list = field(default_factory=list)
    best_partial: float = 0.0
    best_shape_match: int = 0

    @property
    def first_cost(self):
        return self.hits[0].cost if self.hits else None


def partial_score(ins, outs):
    """How close this state is to the demonstration outputs, in [0, 1].

    Cell agreement where shapes line up; a shape mismatch scores zero for that
    pair. Deliberately crude — it has to be cheap enough to run on every state.
    """
    tot = 0.0
    nmatch = 0
    for a, b in zip(ins, outs):
        if a.shape == b.shape:
            nmatch += 1
            tot += float((a == b).mean())
    return tot / len(outs), nmatch


# ---------------------------------------------------------------- fitted tails

def fit_colourmap(ins, outs):
    """Learn a per-colour recolouring consistent with every demonstration pair."""
    mapping = np.full(10, -1, dtype=np.int16)
    for a, b in zip(ins, outs):
        if a.shape != b.shape:
            return None
        av = a.ravel()
        bv = b.ravel()
        for c in np.unique(av):
            vals = np.unique(bv[av == c])
            if vals.size != 1:
                return None
            v = int(vals[0])
            c = int(c)
            if mapping[c] == -1:
                mapping[c] = v
            elif mapping[c] != v:
                return None
    seen = [c for c in range(10) if mapping[c] != -1]
    if not seen or all(mapping[c] == c for c in seen):
        return None
    return mapping


def apply_colourmap(g, mapping):
    out = g.copy()
    for c in np.unique(g):
        v = mapping[int(c)]
        if v == -1:
            return None     # colour never seen in training: the map is unsafe
        out[g == c] = v
    return out


def fit_constant(outs):
    first = outs[0]
    for o in outs[1:]:
        if o.shape != first.shape or not np.array_equal(o, first):
            return None
    return first


# ---------------------------------------------------------------- the search

class _PrimCache:
    """Memoises primitive results per (primitive, grid).

    Cache hits do not refund budget: the budget measures logical work, so that
    the accuracy-vs-budget curve is a property of the search, not of the cache.
    """

    def __init__(self):
        self.d = {}

    def apply(self, name, fn, g):
        k = (name, ghash(g))
        if k in self.d:
            return self.d[k]
        try:
            r = fn(g)
        except Exception:
            r = None
        if r is not None and not valid(r):
            r = None
        if r is not None:
            r = np.ascontiguousarray(r, dtype=np.int8)
        self.d[k] = r
        return r


def search(demo_in, demo_out, test_in, budget: Budget, max_depth: int = 3,
           max_hits: int = 8, max_states: int = 60000) -> SearchResult:
    res = SearchResult()
    cache = _PrimCache()

    start = (tuple(demo_in), tuple(test_in))
    seen = {_key(start)}
    frontier = deque([(start, ())])
    res.states_seen = 1

    def check(state, prog):
        ins, tst = state
        ps, nm = partial_score(ins, demo_out)
        if ps > res.best_partial or nm > res.best_shape_match:
            res.best_partial = max(res.best_partial, ps)
            res.best_shape_match = max(res.best_shape_match, nm)
            res.progress.append((budget.used, round(res.best_partial, 4), res.best_shape_match))
        if all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(ins, demo_out)):
            res.hits.append(Hit(prog, "", [t.copy() for t in tst], budget.used))
            return True
        cm = fit_colourmap(ins, demo_out)
        if cm is not None:
            preds = [apply_colourmap(t, cm) for t in tst]
            if all(p is not None for p in preds):
                res.hits.append(Hit(prog, "colourmap", preds, budget.used))
                return True
        return False

    check(start, ())
    const = fit_constant(demo_out)
    if const is not None:
        res.hits.append(Hit((), "constant", [const.copy() for _ in test_in], budget.used))

    stop = None
    while frontier and stop is None:
        if len(res.hits) >= max_hits:
            stop = "hits"
            break
        state, prog = frontier.popleft()
        if len(prog) >= max_depth:
            continue
        res.depth_reached = max(res.depth_reached, len(prog) + 1)
        ins, tst = state

        for name in PRIM_ORDER:
            if budget.exhausted:
                stop = "budget" if budget.used >= budget.cap else "time"
                break
            budget.spend(1)
            fn = PRIMS[name]

            new_ins = []
            for g in ins:
                r = cache.apply(name, fn, g)
                if r is None:
                    break
                new_ins.append(r)
            if len(new_ins) != len(ins):
                continue

            new_tst = []
            for g in tst:
                r = cache.apply(name, fn, g)
                if r is None:
                    break
                new_tst.append(r)
            if len(new_tst) != len(tst):
                continue

            ns = (tuple(new_ins), tuple(new_tst))
            k = _key(ns)
            if k in seen:
                continue
            seen.add(k)
            res.states_seen += 1

            if check(ns, prog + (name,)):
                if len(res.hits) >= max_hits:
                    stop = "hits"
                    break
                continue
            if res.states_seen < max_states:
                frontier.append((ns, prog + (name,)))

    res.stopped = stop or "space"
    res.used = budget.used
    res.seconds = budget.elapsed
    return res


def _key(state):
    ins, tst = state
    return b"|".join(ghash(g) for g in ins) + b"#" + b"|".join(ghash(g) for g in tst)


# ---------------------------------------------------------------- predictions

def two_attempts(hits, n_test: int):
    """Two distinct predictions per test input, in discovery order.

    Discovery order is composition depth, shortest first. That description-length
    prior is the only ranking used — there is no learned scorer here.
    """
    out = []
    for i in range(n_test):
        picked = []
        keys = set()
        for h in hits:
            g = h.preds[i]
            if g is None:
                continue
            k = ghash(g)
            if k in keys:
                continue
            keys.add(k)
            picked.append(g)
            if len(picked) == 2:
                break
        if not picked:
            picked = [np.zeros((1, 1), dtype=np.int8)]
        while len(picked) < 2:
            picked.append(picked[0])
        out.append(picked[:2])
    return out
