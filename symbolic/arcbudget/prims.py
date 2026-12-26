"""Unary grid->grid primitives for the composition search.

Every primitive takes a single grid and returns a grid or None. They carry no
free parameters: anything that needs fitting to the demonstrations lives in
solvers.py instead. Keeping this set parameter-free is what makes the search
budget a clean, hardware-independent unit of test-time compute.
"""
from __future__ import annotations

import numpy as np
from collections import Counter

from .core import (
    MAXDIM, background, components, crop_content, panels, equal_split, valid,
)


def _ok(g):
    return g if valid(g) else None


# ---------------------------------------------------------------- geometry

def identity(g):
    return g


def rot90(g):
    return np.rot90(g, 1).copy()


def rot180(g):
    return np.rot90(g, 2).copy()


def rot270(g):
    return np.rot90(g, 3).copy()


def fliph(g):
    return np.fliplr(g).copy()


def flipv(g):
    return np.flipud(g).copy()


def transpose(g):
    return g.T.copy()


def antitranspose(g):
    return np.rot90(g, 2).T.copy()


# ---------------------------------------------------------------- cropping

def crop_bg(g):
    bg = background(g)
    return _ok(crop_content(g, bg))


def crop_zero(g):
    return _ok(crop_content(g, 0))


def _trim(g, n=1):
    h, w = g.shape
    if h <= 2 * n or w <= 2 * n:
        return None
    return g[n:h - n, n:w - n].copy()


def trim_border(g):
    return _ok(_trim(g, 1))


def largest_object(g):
    return _pick_object(g, key=lambda o: (o.size, -o.r0, -o.c0), best=max)


def smallest_object(g):
    return _pick_object(g, key=lambda o: (-o.size, -o.r0, -o.c0), best=max)


def unique_colour_object(g):
    """The object whose colour appears exactly once among objects."""
    bg = background(g)
    objs = components(g, bg, diag=True, same_colour=True)
    if len(objs) < 2:
        return None
    cnt = Counter(o.colours for o in objs)
    singles = [o for o in objs if cnt[o.colours] == 1]
    if len(singles) != 1:
        return None
    return _ok(singles[0].patch.copy())


def unique_shape_object(g):
    """The object whose mask shape is unlike every other object's."""
    bg = background(g)
    objs = components(g, bg, diag=True, same_colour=False)
    if len(objs) < 3:
        return None
    keys = [o.mask.tobytes() + bytes(o.mask.shape) for o in objs]
    cnt = Counter(keys)
    singles = [o for o, k in zip(objs, keys) if cnt[k] == 1]
    if len(singles) != 1:
        return None
    return _ok(singles[0].patch.copy())


def most_common_object(g):
    """A representative of the most frequently repeated object shape."""
    bg = background(g)
    objs = components(g, bg, diag=True, same_colour=False)
    if len(objs) < 2:
        return None
    keys = [o.patch.tobytes() + bytes(o.patch.shape) for o in objs]
    cnt = Counter(keys)
    k, n = cnt.most_common(1)[0]
    if n < 2:
        return None
    for o, kk in zip(objs, keys):
        if kk == k:
            return _ok(o.patch.copy())
    return None


def _pick_object(g, key, best):
    bg = background(g)
    objs = components(g, bg, diag=True, same_colour=False)
    if not objs:
        return None
    ranked = sorted(objs, key=key)
    o = ranked[-1] if best is max else ranked[0]
    # reject ties: ambiguous selection is a silent source of wrong answers
    if len(objs) > 1 and key(ranked[-1]) == key(ranked[-2]):
        return None
    return _ok(o.patch.copy())


# ---------------------------------------------------------------- panels

def _panel_pick(g, how):
    p = panels(g)
    if p is None:
        return None
    ps, _, _ = p
    ps = [x for x in ps if x.size]
    if len(ps) < 2:
        return None
    return how(ps)


def panel_most_colours(g):
    def how(ps):
        n = [len(np.unique(x)) for x in ps]
        m = max(n)
        if n.count(m) != 1:
            return None
        return ps[n.index(m)].copy()
    return _ok(_panel_pick(g, how))


def panel_fewest_colours(g):
    def how(ps):
        n = [len(np.unique(x)) for x in ps]
        m = min(n)
        if n.count(m) != 1:
            return None
        return ps[n.index(m)].copy()
    return _ok(_panel_pick(g, how))


def panel_unique(g):
    """The one panel that differs from all the others."""
    def how(ps):
        shapes = set(x.shape for x in ps)
        if len(shapes) != 1:
            return None
        keys = [x.tobytes() for x in ps]
        cnt = Counter(keys)
        singles = [x for x, k in zip(ps, keys) if cnt[k] == 1]
        if len(singles) != 1:
            return None
        return singles[0].copy()
    return _ok(_panel_pick(g, how))


def panel_most_filled(g):
    def how(ps):
        n = [int((x != background(x)).sum()) for x in ps]
        m = max(n)
        if n.count(m) != 1:
            return None
        return ps[n.index(m)].copy()
    return _ok(_panel_pick(g, how))


def _cellwise_panels(g, op):
    p = panels(g)
    ps = None
    if p is not None:
        ps, _, _ = p
    if ps is None or len(set(x.shape for x in ps)) != 1 or len(ps) < 2:
        # fall back to an equal halving, both axes
        for nr, nc in ((1, 2), (2, 1), (1, 3), (3, 1)):
            q = equal_split(g, nr, nc)
            if q is not None:
                ps = q
                break
        else:
            return None
    if len(set(x.shape for x in ps)) != 1 or len(ps) < 2:
        return None
    return op(ps)


def _binmask(x):
    return x != background(x)


def panels_and(g):
    def op(ps):
        m = _binmask(ps[0])
        for x in ps[1:]:
            m = m & _binmask(x)
        return m.astype(np.int8)
    return _ok(_cellwise_panels(g, op))


def panels_or(g):
    def op(ps):
        m = _binmask(ps[0])
        for x in ps[1:]:
            m = m | _binmask(x)
        return m.astype(np.int8)
    return _ok(_cellwise_panels(g, op))


def panels_xor(g):
    def op(ps):
        m = _binmask(ps[0])
        for x in ps[1:]:
            m = m ^ _binmask(x)
        return m.astype(np.int8)
    return _ok(_cellwise_panels(g, op))


def panels_nand(g):
    def op(ps):
        m = _binmask(ps[0])
        for x in ps[1:]:
            m = m & _binmask(x)
        return (~m).astype(np.int8)
    return _ok(_cellwise_panels(g, op))


# ---------------------------------------------------------------- tiling

def tile2x2(g):
    return _ok(np.tile(g, (2, 2)) if g.shape[0] * 2 <= MAXDIM and g.shape[1] * 2 <= MAXDIM else None)


def tile3x3(g):
    return _ok(np.tile(g, (3, 3)) if g.shape[0] * 3 <= MAXDIM and g.shape[1] * 3 <= MAXDIM else None)


def tile1x2(g):
    return _ok(np.tile(g, (1, 2)) if g.shape[1] * 2 <= MAXDIM else None)


def tile2x1(g):
    return _ok(np.tile(g, (2, 1)) if g.shape[0] * 2 <= MAXDIM else None)


def mirror_right(g):
    if g.shape[1] * 2 > MAXDIM:
        return None
    return np.concatenate([g, np.fliplr(g)], axis=1).copy()


def mirror_left(g):
    if g.shape[1] * 2 > MAXDIM:
        return None
    return np.concatenate([np.fliplr(g), g], axis=1).copy()


def mirror_down(g):
    if g.shape[0] * 2 > MAXDIM:
        return None
    return np.concatenate([g, np.flipud(g)], axis=0).copy()


def mirror_up(g):
    if g.shape[0] * 2 > MAXDIM:
        return None
    return np.concatenate([np.flipud(g), g], axis=0).copy()


def quad_mirror(g):
    if g.shape[0] * 2 > MAXDIM or g.shape[1] * 2 > MAXDIM:
        return None
    top = np.concatenate([g, np.fliplr(g)], axis=1)
    return np.concatenate([top, np.flipud(top)], axis=0).copy()


def upscale2(g):
    return _ok(np.kron(g, np.ones((2, 2), dtype=np.int8)) if g.shape[0] * 2 <= MAXDIM and g.shape[1] * 2 <= MAXDIM else None)


def upscale3(g):
    return _ok(np.kron(g, np.ones((3, 3), dtype=np.int8)) if g.shape[0] * 3 <= MAXDIM and g.shape[1] * 3 <= MAXDIM else None)


def downscale(g):
    """Inverse of an integer upscale, when the grid is genuinely blocky."""
    h, w = g.shape
    for k in (3, 2, 4, 5):
        if h % k or w % k:
            continue
        blocks = g.reshape(h // k, k, w // k, k)
        if np.all(blocks == blocks[:, :1, :, :1]):
            return g[::k, ::k].copy()
    return None


def dedup_rows_cols(g):
    """Collapse consecutive duplicate rows and columns."""
    keep_r = [0] + [i for i in range(1, g.shape[0]) if not np.array_equal(g[i], g[i - 1])]
    x = g[keep_r]
    keep_c = [0] + [j for j in range(1, x.shape[1]) if not np.array_equal(x[:, j], x[:, j - 1])]
    out = x[:, keep_c].copy()
    return None if out.shape == g.shape else _ok(out)


# ---------------------------------------------------------------- colour

def to_binary(g):
    bg = background(g)
    return (g != bg).astype(np.int8)


def _replace(g, a, b):
    out = g.copy()
    out[g == a] = b
    return out


def swap_two_colours(g):
    """Only well-defined when the grid uses exactly two colours."""
    cs = sorted(int(v) for v in np.unique(g))
    if len(cs) != 2:
        return None
    out = g.copy()
    out[g == cs[0]] = cs[1]
    out[g == cs[1]] = cs[0]
    return out


def keep_most_common_colour(g):
    bg = background(g)
    vals, counts = np.unique(g[g != bg], return_counts=True)
    if len(vals) < 2:
        return None
    c = int(vals[counts.argmax()])
    out = np.full(g.shape, bg, dtype=np.int8)
    out[g == c] = c
    return out


def keep_least_common_colour(g):
    bg = background(g)
    vals, counts = np.unique(g[g != bg], return_counts=True)
    if len(vals) < 2:
        return None
    c = int(vals[counts.argmin()])
    out = np.full(g.shape, bg, dtype=np.int8)
    out[g == c] = c
    return out


# ---------------------------------------------------------------- gravity

def _gravity(g, axis, reverse):
    bg = background(g)
    out = np.full(g.shape, bg, dtype=np.int8)
    if axis == 0:
        for j in range(g.shape[1]):
            col = [v for v in g[:, j].tolist() if v != bg]
            if reverse:
                out[:len(col), j] = col
            else:
                out[g.shape[0] - len(col):, j] = col
    else:
        for i in range(g.shape[0]):
            row = [v for v in g[i].tolist() if v != bg]
            if reverse:
                out[i, :len(row)] = row
            else:
                out[i, g.shape[1] - len(row):] = row
    return out


def gravity_down(g):
    return _gravity(g, 0, False)


def gravity_up(g):
    return _gravity(g, 0, True)


def gravity_right(g):
    return _gravity(g, 1, False)


def gravity_left(g):
    return _gravity(g, 1, True)


# ---------------------------------------------------------------- symmetry

def _sym_fill(g, hole):
    """Fill cells of colour `hole` using whichever global symmetries hold elsewhere."""
    known = g != hole
    if not known.any() or known.all():
        return None
    h, w = g.shape
    maps = []
    if h == w:
        maps += [lambda r, c: (c, r), lambda r, c: (w - 1 - c, h - 1 - r)]
    maps += [
        lambda r, c: (r, w - 1 - c),
        lambda r, c: (h - 1 - r, c),
        lambda r, c: (h - 1 - r, w - 1 - c),
    ]
    good = []
    for m in maps:
        ok = True
        for r in range(h):
            for c in range(w):
                rr, cc = m(r, c)
                if known[r, c] and known[rr, cc] and g[r, c] != g[rr, cc]:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            good.append(m)
    if not good:
        return None
    out = g.copy()
    changed = True
    rounds = 0
    while changed and rounds < 6:
        changed = False
        rounds += 1
        for r in range(h):
            for c in range(w):
                if out[r, c] != hole:
                    continue
                for m in good:
                    rr, cc = m(r, c)
                    if out[rr, cc] != hole:
                        out[r, c] = out[rr, cc]
                        changed = True
                        break
    if (out == hole).all() or np.array_equal(out, g):
        return None
    return out


def symmetry_fill_bg(g):
    return _ok(_sym_fill(g, background(g)))


def symmetry_fill_rare(g):
    """Treat the rarest colour as the occlusion mask."""
    vals, counts = np.unique(g, return_counts=True)
    if len(vals) < 2:
        return None
    hole = int(vals[counts.argmin()])
    return _ok(_sym_fill(g, hole))


def symmetry_patch_bg(g):
    """Like symmetry_fill_bg but returns only the repaired region."""
    bg = background(g)
    filled = _sym_fill(g, bg)
    if filled is None:
        return None
    nz = np.argwhere(g == bg)
    if nz.size == 0:
        return None
    r0, c0 = nz.min(axis=0)
    r1, c1 = nz.max(axis=0)
    return _ok(filled[r0:r1 + 1, c0:c1 + 1].copy())


def symmetry_patch_rare(g):
    vals, counts = np.unique(g, return_counts=True)
    if len(vals) < 2:
        return None
    hole = int(vals[counts.argmin()])
    filled = _sym_fill(g, hole)
    if filled is None:
        return None
    nz = np.argwhere(g == hole)
    r0, c0 = nz.min(axis=0)
    r1, c1 = nz.max(axis=0)
    return _ok(filled[r0:r1 + 1, c0:c1 + 1].copy())


# ---------------------------------------------------------------- misc

def outline_objects(g):
    bg = background(g)
    objs = components(g, bg, diag=False, same_colour=True)
    if not objs:
        return None
    out = np.full(g.shape, bg, dtype=np.int8)
    for o in objs:
        m = o.mask
        for r in range(o.h):
            for c in range(o.w):
                if not m[r, c]:
                    continue
                edge = (
                    r == 0 or c == 0 or r == o.h - 1 or c == o.w - 1
                    or not m[r - 1, c] or not m[r + 1, c]
                    or not m[r, c - 1] or not m[r, c + 1]
                )
                if edge:
                    out[o.r0 + r, o.c0 + c] = o.patch[r, c]
    return None if np.array_equal(out, g) else out


def fill_holes(g):
    """Fill background regions not connected to the border."""
    bg = background(g)
    h, w = g.shape
    from collections import deque
    seen = np.zeros((h, w), dtype=bool)
    q = deque()
    for i in range(h):
        for j in (0, w - 1):
            if g[i, j] == bg and not seen[i, j]:
                seen[i, j] = True
                q.append((i, j))
    for j in range(w):
        for i in (0, h - 1):
            if g[i, j] == bg and not seen[i, j]:
                seen[i, j] = True
                q.append((i, j))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not seen[nr, nc] and g[nr, nc] == bg:
                seen[nr, nc] = True
                q.append((nr, nc))
    holes = (g == bg) & ~seen
    if not holes.any():
        return None
    out = g.copy()
    out[holes] = 4 if bg != 4 else 5
    return out


def half_top(g):
    h = g.shape[0]
    return _ok(g[: h // 2].copy() if h >= 2 else None)


def half_bottom(g):
    h = g.shape[0]
    return _ok(g[(h + 1) // 2:].copy() if h >= 2 else None)


def half_left(g):
    w = g.shape[1]
    return _ok(g[:, : w // 2].copy() if w >= 2 else None)


def half_right(g):
    w = g.shape[1]
    return _ok(g[:, (w + 1) // 2:].copy() if w >= 2 else None)


def _fractal(g, invert):
    h, w = g.shape
    if h * h > MAXDIM or w * w > MAXDIM:
        return None
    bg = background(g)
    sel = (g == bg) if invert else (g != bg)
    out = np.full((h * h, w * w), bg, dtype=np.int8)
    for i in range(h):
        for j in range(w):
            if sel[i, j]:
                out[i * h:(i + 1) * h, j * w:(j + 1) * w] = g
    return out


def fractal(g):
    return _ok(_fractal(g, False))


def fractal_inv(g):
    return _ok(_fractal(g, True))


def drop_empty_lines(g):
    """Remove rows and columns that are entirely background."""
    bg = background(g)
    r = [i for i in range(g.shape[0]) if not (g[i] == bg).all()]
    c = [j for j in range(g.shape[1]) if not (g[:, j] == bg).all()]
    if not r or not c or (len(r) == g.shape[0] and len(c) == g.shape[1]):
        return None
    return _ok(g[np.ix_(r, c)].copy())


def add_border(g):
    bg = background(g)
    h, w = g.shape
    if h + 2 > MAXDIM or w + 2 > MAXDIM:
        return None
    out = np.full((h + 2, w + 2), bg, dtype=np.int8)
    out[1:-1, 1:-1] = g
    return out


def majority_panel(g):
    """The panel shape that repeats most often across the partition."""
    def how(ps):
        if len(set(x.shape for x in ps)) != 1:
            return None
        keys = [x.tobytes() for x in ps]
        cnt = Counter(keys)
        k, n = cnt.most_common(1)[0]
        if n < 2 or list(cnt.values()).count(n) != 1:
            return None
        return ps[keys.index(k)].copy()
    return _ok(_panel_pick(g, how))


def panel_first(g):
    return _ok(_panel_pick(g, lambda ps: ps[0].copy()))


def panel_last(g):
    return _ok(_panel_pick(g, lambda ps: ps[-1].copy()))


def strip_separators(g):
    """Drop the separator lines, keeping every panel butted together."""
    p = panels(g)
    if p is None:
        return None
    ps, nr, nc = p
    if len(set(x.shape for x in ps)) != 1:
        return None
    rows = [np.concatenate(ps[i * nc:(i + 1) * nc], axis=1) for i in range(nr)]
    return _ok(np.concatenate(rows, axis=0).copy())


def diag_mirror_fill(g):
    """Overlay the grid with its own transpose where the transpose is non-background."""
    if g.shape[0] != g.shape[1]:
        return None
    bg = background(g)
    t = g.T
    out = g.copy()
    m = (out == bg) & (t != bg)
    if not m.any():
        return None
    out[m] = t[m]
    return out


PRIMS = {
    "fractal": fractal, "fractal_inv": fractal_inv,
    "drop_empty_lines": drop_empty_lines, "add_border": add_border,
    "majority_panel": majority_panel, "panel_first": panel_first,
    "panel_last": panel_last, "strip_separators": strip_separators,
    "diag_mirror_fill": diag_mirror_fill,
    # geometry
    "rot90": rot90, "rot180": rot180, "rot270": rot270,
    "fliph": fliph, "flipv": flipv, "transpose": transpose, "antitranspose": antitranspose,
    # cropping / selection
    "crop_bg": crop_bg, "crop_zero": crop_zero, "trim_border": trim_border,
    "largest_object": largest_object, "smallest_object": smallest_object,
    "unique_colour_object": unique_colour_object, "unique_shape_object": unique_shape_object,
    "most_common_object": most_common_object,
    # panels
    "panel_most_colours": panel_most_colours, "panel_fewest_colours": panel_fewest_colours,
    "panel_unique": panel_unique, "panel_most_filled": panel_most_filled,
    "panels_and": panels_and, "panels_or": panels_or, "panels_xor": panels_xor,
    "panels_nand": panels_nand,
    # tiling / scaling
    "tile2x2": tile2x2, "tile3x3": tile3x3, "tile1x2": tile1x2, "tile2x1": tile2x1,
    "mirror_right": mirror_right, "mirror_left": mirror_left,
    "mirror_down": mirror_down, "mirror_up": mirror_up, "quad_mirror": quad_mirror,
    "upscale2": upscale2, "upscale3": upscale3, "downscale": downscale,
    "dedup_rows_cols": dedup_rows_cols,
    # colour
    "to_binary": to_binary, "swap_two_colours": swap_two_colours,
    "keep_most_common_colour": keep_most_common_colour,
    "keep_least_common_colour": keep_least_common_colour,
    # motion
    "gravity_down": gravity_down, "gravity_up": gravity_up,
    "gravity_right": gravity_right, "gravity_left": gravity_left,
    # symmetry
    "symmetry_fill_bg": symmetry_fill_bg, "symmetry_fill_rare": symmetry_fill_rare,
    "symmetry_patch_bg": symmetry_patch_bg, "symmetry_patch_rare": symmetry_patch_rare,
    # misc
    "outline_objects": outline_objects, "fill_holes": fill_holes,
    "half_top": half_top, "half_bottom": half_bottom,
    "half_left": half_left, "half_right": half_right,
}
