"""What a drawing means. Players draw loosely: an outline whose ends do not meet, or a letter coloured in. All strokes of one drawing are
one symbol. Here small gaps are closed and outlines are filled, so that every drawing gives the solid letter that was meant.
The strokes themselves are never changed. Units: 100 to a line pitch."""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
X0, Y0, H = 150, 140, 300                                  # where (0, 0) falls in the picture, and its height


def draw(lines, w):
    im = Image.new('1', (w, H))
    d = ImageDraw.Draw(im)
    for p, t in lines:
        z = [(x + X0, y + Y0) for x, y in p]
        r = max(1, t) / 2
        if len(z) > 1:
            d.line(z, fill=1, width=max(1, round(t)), joint='curve')
        for x, y in (z[0], z[-1]):
            d.ellipse((x - r, y - r, x + r, y + r), fill=1)
    return np.asarray(im)


def closed_in(a, ink):
    """places shut in by the lines. those that lie on ink are the inside of an outline; the others are holes, as in samekh, and stay open"""
    n, k = nd.label(~a)
    out = np.zeros_like(a)
    edge = set(np.concatenate([n[0], n[-1], n[:, 0], n[:, -1]]))
    size = np.bincount(n.ravel(), minlength=k + 1)
    on = np.bincount(n.ravel(), ink.ravel(), minlength=k + 1)
    for i in range(1, k + 1):
        if i not in edge and on[i] >= .3 * size[i]:
            r = n == i
            h, m = nd.label(r & ~ink)                      # a real hole in the ink, away from the line, stays a hole
            rim = set(h[nd.binary_dilation(~r, iterations=2)])
            for j in range(1, m + 1):
                if j not in rim and (h == j).sum() >= 60:
                    r &= h != j
            out |= r
    return out


def joins(S, far):
    """lines from loose ends to the nearest loose end or line, nearest first; each end is used once"""
    E = [(n, e, np.array(s['p'][e], float)) for n, s in enumerate(S) if len(s['p']) > 1 for e in (0, -1)]
    long = [sum(np.hypot(*np.diff(np.array(s['p'], float), axis=0).T)) if len(s['p']) > 1 else 0 for s in S]
    C = []
    for i, (n, e, a) in enumerate(E):
        for j, (m, f, b) in enumerate(E):
            d = float(np.hypot(*(a - b)))
            if j > i and d <= far and (n != m or long[n] > 2.5 * d):
                C.append((d, i, j, a, b))
        for m, s in enumerate(S):
            if m != n:
                q = np.array(s['p'], float)
                v = np.hypot(*(q - a).T)
                if v.min() <= far * .7:
                    C.append((float(v.min()) + 2, i, None, a, q[v.argmin()]))   # an end is preferred to the middle of a line
    used, out = set(), []
    for d, i, j, a, b in sorted(C, key=lambda c: c[0]):
        if i in used or j in used:
            continue
        used |= {i} if j is None else {i, j}
        S_ = S[E[i][0]]
        if d > S_['w']:
            out.append(([tuple(a), tuple(b)], max(1.5, S_['w'])))
    return out


def meant(strokes, ink):
    """strokes: [{'w': width, 'p': [[x, y], ...]}]; ink: polygons of the ink underneath. gives the solid letter as a picture, and what was done"""
    top = max([p[0] for s in strokes for p in s['p']] + [float(q[:, 0].max()) for q in ink])
    w = int(X0 * 2 + max(0, top))
    under = np.zeros((H, w), bool)
    for q in ink:
        im = Image.new('1', (w, H))
        ImageDraw.Draw(im).polygon([(x + X0, y + Y0) for x, y in q], fill=1)
        under ^= np.asarray(im)
    base = [(s['p'], s['w']) for s in strokes]
    a = draw(base, w)
    tries = [([], closed_in(a, under))]
    for far in (8, 14, 22, 30):
        J = joins(strokes, far)
        tries.append((J, closed_in(draw(base + J, w), under)))
    most = max(f.sum() for _, f in tries)
    gain = most - tries[0][1].sum() >= 40                  # gaps are closed only when that shuts in more of the letter
    J, f = next(t for t in tries if t[1].sum() >= .9 * most) if gain else tries[0]
    solid = draw(base + J, w) | f
    kind = 'outline' if f.sum() > .35 * solid.sum() else 'filled in' if (solid & under).sum() > .5 * under.sum() or max(s['w'] for s in strokes) >= 6 else 'lines'
    return solid, dict(drawn_as=kind, gaps_closed=len(J), closing_lines=[[[round(float(v), 1) for v in p] for p in z] for z, _ in J], one_symbol=True, meant_area=int(solid.sum()), drawn_area=int(a.sum()))
