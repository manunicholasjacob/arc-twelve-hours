"""Grid representation and object extraction for ARC tasks.

Grids are numpy int8 arrays of shape (H, W) with values 0..9. 0 is conventionally
background but is not treated as special except where a primitive says so.
"""
from __future__ import annotations

import numpy as np
from collections import Counter, deque
from dataclasses import dataclass

MAXDIM = 30


def to_grid(lst) -> np.ndarray:
    return np.asarray(lst, dtype=np.int8)


def to_list(g: np.ndarray):
    return [[int(v) for v in row] for row in g]


def valid(g) -> bool:
    return (
        isinstance(g, np.ndarray)
        and g.ndim == 2
        and 0 < g.shape[0] <= MAXDIM
        and 0 < g.shape[1] <= MAXDIM
        and g.dtype != object
    )


def ghash(g: np.ndarray) -> bytes:
    """Cheap exact hash key for a grid."""
    return g.shape[0].to_bytes(1, "little") + g.shape[1].to_bytes(1, "little") + g.tobytes()


def background(g: np.ndarray) -> int:
    """Most common colour, tie-broken toward 0."""
    vals, counts = np.unique(g, return_counts=True)
    m = counts.max()
    cands = [int(v) for v, c in zip(vals, counts) if c == m]
    return 0 if 0 in cands else cands[0]


def colours(g: np.ndarray):
    return set(int(v) for v in np.unique(g))


# ---------------------------------------------------------------- objects

NEIGH4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
NEIGH8 = NEIGH4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))


@dataclass
class Obj:
    """A connected component. `mask` is relative to the bounding box."""
    r0: int
    c0: int
    mask: np.ndarray          # bool, (h, w)
    patch: np.ndarray         # int8, (h, w), background-filled outside mask
    colours: tuple

    @property
    def h(self):
        return self.mask.shape[0]

    @property
    def w(self):
        return self.mask.shape[1]

    @property
    def size(self):
        return int(self.mask.sum())


def components(g: np.ndarray, bg: int, diag: bool = False, same_colour: bool = True):
    """Connected components of non-background cells."""
    h, w = g.shape
    seen = np.zeros((h, w), dtype=bool)
    neigh = NEIGH8 if diag else NEIGH4
    out = []
    for i in range(h):
        for j in range(w):
            if seen[i, j] or g[i, j] == bg:
                continue
            col = g[i, j]
            q = deque([(i, j)])
            seen[i, j] = True
            cells = []
            while q:
                r, c = q.popleft()
                cells.append((r, c))
                for dr, dc in neigh:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and not seen[nr, nc] and g[nr, nc] != bg:
                        if same_colour and g[nr, nc] != col:
                            continue
                        seen[nr, nc] = True
                        q.append((nr, nc))
            rs = [r for r, _ in cells]
            cs = [c for _, c in cells]
            r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
            mask = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=bool)
            patch = np.full(mask.shape, bg, dtype=np.int8)
            for r, c in cells:
                mask[r - r0, c - c0] = True
                patch[r - r0, c - c0] = g[r, c]
            out.append(Obj(r0, c0, mask, patch, tuple(sorted(set(int(x) for x in patch[mask])))))
    return out


def crop_content(g: np.ndarray, bg: int):
    """Bounding box of non-background cells."""
    nz = np.argwhere(g != bg)
    if nz.size == 0:
        return None
    r0, c0 = nz.min(axis=0)
    r1, c1 = nz.max(axis=0)
    return g[r0:r1 + 1, c0:c1 + 1]


# ---------------------------------------------------------------- separators

def separator_lines(g: np.ndarray):
    """Full rows/cols of a single colour that partition the grid.

    Returns (colour, row_indices, col_indices) or None.
    """
    h, w = g.shape
    rows = [i for i in range(h) if len(set(g[i].tolist())) == 1]
    cols = [j for j in range(w) if len(set(g[:, j].tolist())) == 1]
    if not rows and not cols:
        return None
    cand = Counter()
    for i in rows:
        cand[int(g[i, 0])] += 1
    for j in cols:
        cand[int(g[0, j])] += 1
    for col, _ in cand.most_common():
        r = [i for i in rows if int(g[i, 0]) == col]
        c = [j for j in cols if int(g[0, j]) == col]
        if not r and not c:
            continue
        # must actually split into >1 panel in at least one axis
        if len(r) + len(c) == 0:
            continue
        return col, r, c
    return None


def panels(g: np.ndarray):
    """Split a grid on separator lines. Returns (list_of_panels, nrows, ncols) or None."""
    sep = separator_lines(g)
    if sep is None:
        return None
    col, r, c = sep
    h, w = g.shape
    rbands = _bands(sorted(r), h)
    cbands = _bands(sorted(c), w)
    if len(rbands) * len(cbands) < 2:
        return None
    out = []
    for a, b in rbands:
        for x, y in cbands:
            out.append(g[a:b, x:y])
    return out, len(rbands), len(cbands)


def _bands(lines, n):
    bands = []
    prev = 0
    for i in lines:
        if i > prev:
            bands.append((prev, i))
        prev = i + 1
    if prev < n:
        bands.append((prev, n))
    return bands


def equal_split(g: np.ndarray, nr: int, nc: int):
    """Split into nr x nc equal tiles, or None if not divisible."""
    h, w = g.shape
    if nr <= 0 or nc <= 0 or h % nr or w % nc:
        return None
    th, tw = h // nr, w // nc
    return [g[i * th:(i + 1) * th, j * tw:(j + 1) * tw] for i in range(nr) for j in range(nc)]
