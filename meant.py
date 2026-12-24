"""What a drawing means. Nobody draws exactly. A drawing says roughly where a symbol is and where it ends, next to its neighbours; it is NOT
the shape of the symbol. The shape comes from the ink. So every drawing gives three pictures:
  drawn  what the player put there, with small gaps closed and outlines filled
  area   how likely each place belongs to the symbol, 0 to 255: high in the middle, one half at the rim, fading outside; softer for rough sketches
  ink    the ink the drawing points to: its best shape. ink between two drawings goes to the one that claims it more
Most people scribble inside the letter's strokes, as if colouring it in: the scribble then stands for the full width of the stroke it runs in.
A zigzag that spills over the ink is read by its sweeps: their length and ends give the width of the symbol, their spacing how exact it is, their curve and
order how the symbol bends. One colour is usually one symbol, but people forget to change colour, so a colour is taken apart where the spacing says so (a guess, and marked as one).
Marks where we have no ink are kept too: they may show something we missed. The strokes themselves are never changed. Units: 100 to a line pitch."""
import base64, io
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.spatial import ConvexHull, QhullError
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


def pen_wide(r):
    """is this closed place shaped like a stroke of the pen: long, and no wider than a stroke? then it is the inside of an outline, also where the ink
    has faded and we have none (learnt from Aaron's first drawing). a hole, as in samekh, is rounder or wider"""
    half = float(nd.distance_transform_edt(r).max())
    return r.sum() >= 60 and half <= 9 and r.sum() / half ** 2 >= 7


def closed_in(a, ink):
    """places shut in by the lines. those that lie on ink are the inside of an outline; the others are holes, as in samekh, and stay open"""
    n, k = nd.label(~a)
    out = np.zeros_like(a)
    edge = set(np.concatenate([n[0], n[-1], n[:, 0], n[:, -1]]))
    size = np.bincount(n.ravel(), minlength=k + 1)
    on = np.bincount(n.ravel(), ink.ravel(), minlength=k + 1)
    for i in range(1, k + 1):
        if i not in edge and (on[i] >= .3 * size[i] or pen_wide(n == i)):
            r = n == i
            if on[i] < .3 * size[i]:                        # faded: what we lack is not a hole
                out |= r
                continue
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


def wide(drawings, ink):
    return int(X0 * 2 + max([0] + [p[0] for g in drawings for s in g for p in s['p']] + [float(q[:, 0].max()) for q in ink]))


def under(ink, w):
    a = np.zeros((H, w), bool)
    for q in ink:
        im = Image.new('1', (w, H))
        ImageDraw.Draw(im).polygon([(x + X0, y + Y0) for x, y in q], fill=1)
        a ^= np.asarray(im)
    return a


def even(p, step=2.):
    """the same line with a point every two units, so that fast and slow drawing count alike"""
    p = np.array(p, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))] if len(p) > 1 else np.zeros(1)
    if d[-1] < step:
        return p[:1]
    s = np.linspace(0, d[-1], int(d[-1] / step) + 1)
    return np.stack([np.interp(s, d, p[:, k]) for k in (0, 1)], 1)


def sweeps(p):
    """cuts a zigzag, or a row of loops, where the pen turns back. each sweep runs from one side of the symbol to the other"""
    q, out, a, far = even(p), [], 0, 0
    for i in range(1, len(q)):
        d, best = np.hypot(*(q[i] - q[a])), np.hypot(*(q[far] - q[a]))
        if d >= best:
            far = i
        elif best >= 5 and np.hypot(*(q[i] - q[far])) > max(4, .35 * best):
            out.append(q[a:far + 1])
            a = far
            far = a + int(np.hypot(*(q[a:i + 1] - q[a]).T).argmax())
    if len(q) - a > 2:
        out.append(q[a:])
    return out


def crossings(q):
    q = q[::3]
    a, b = q[:-1], q[1:]
    side = lambda o, u, v: (u[..., 0] - o[..., 0]) * (v[..., 1] - o[..., 1]) - (u[..., 1] - o[..., 1]) * (v[..., 0] - o[..., 0])
    A, B, C, D = a[:, None], b[:, None], a[None], b[None]
    x = (side(A, B, C) * side(A, B, D) < 0) & (side(C, D, A) * side(C, D, B) < 0)
    return int(np.triu(x, 2).sum())


def swept(strokes, ground):
    """a squiggle over the place of a symbol: the space between neighbouring sweeps, out to their ends, bending where they bend. None if it is not one"""
    runs = []
    for g in strokes:
        q = even(g['p'])
        if len(q) < 3:
            continue
        w = sweeps(g['p'])
        n = np.hypot(*np.diff(q, axis=0).T).sum()
        closed = np.hypot(*(q[0] - q[-1])) <= max(14, .12 * n) and crossings(q) <= 1        # an outline that comes back to its start
        x, y = (q + [X0, Y0]).astype(int).T
        on = ground[y.clip(0, H - 1), x.clip(0, ground.shape[1] - 1)].mean()
        if len(w) >= 3 and not closed and not (len(w) <= 4 and on > .85):                   # few turns, all on the ink: the letter's own line
            runs.append(w)
    single = [even(g['p']) for g in strokes if len(even(g['p'])) > 2]
    if not runs and len(single) >= 3:                      # hatching with the pen lifted: separate lines side by side
        v = np.array([s[-1] - s[0] for s in single])
        n = np.hypot(*v.T)
        ang = np.arctan2(v[:, 1], v[:, 0]) * 2
        mid = np.array([s.mean(0) for s in single])
        if n.min() > 4 and abs(np.exp(1j * ang).mean()) > .85 and np.hypot(*np.diff(mid, axis=0).T).max() <= max(12, .9 * np.median(n)):
            runs = [single]
    if not runs:
        return None
    im = Image.new('1', (ground.shape[1], H))
    d = ImageDraw.Draw(im)
    for w in runs:
        for a, b in zip(w, w[1:]):
            q = np.concatenate([a, b]) + [X0, Y0]
            try:
                d.polygon([tuple(z) for z in q[ConvexHull(q).vertices]], fill=1)
            except QhullError:
                pass
    W = [s for w in runs for s in w]
    size = [float(np.hypot(*(s[-1] - s[0]))) for s in W]
    gap = [float(np.hypot(*(b.mean(0) - a.mean(0)))) for w in runs for a, b in zip(w, w[1:])]
    off = lambda s, v: np.abs(v[0] * (s[:, 1] - s[0, 1]) - v[1] * (s[:, 0] - s[0, 0])).max() / max(1e-6, np.hypot(*v))
    bow = [float(off(s, s[-1] - s[0])) for s in W]          # how far a sweep bows out from a straight line
    rnd = lambda z: [round(float(v), 1) for v in z]
    return np.asarray(im), dict(sweeps=len(W), sweep_length=round(float(np.median(size)), 1), sweep_lengths=rnd(size), spacing=round(float(np.median(gap)), 1), curve=round(float(np.median(bow)), 1),
                                ends=[rnd(z) for w in runs for z in [w[0][0]] + [s[-1] for s in w]], middle_line=[rnd(s.mean(0)) for s in W])


def fuse(a, r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return nd.binary_closing(np.pad(a, r + 2), x * x + y * y <= r * r)[r + 2:-r - 2, r + 2:-r - 2]


def along(seed, ground, reach):
    """steps from the scribble to each place, going through ink only"""
    d = np.where(seed, 0., np.inf)
    cur, n = seed.copy(), 0
    plus, box = nd.generate_binary_structure(2, 1), np.ones((3, 3), bool)
    while n < reach:
        n += 1
        new = nd.binary_dilation(cur, box if n % 3 == 0 else plus) & ground & ~cur
        if not new.any():
            break
        d[new] = n
        cur |= new
    return d


def turning(strokes):
    """how much the pen turned in all, in half turns"""
    s = 0
    for g in strokes:
        d = np.diff(even(g['p'], 3.), axis=0)
        if len(d) > 1:
            v = np.diff(np.arctan2(d[:, 1], d[:, 0]))
            s += np.abs((v + np.pi) % (2 * np.pi) - np.pi).sum()
    return s / np.pi


def one(strokes, ground):
    w = ground.shape[1]
    base = [(s['p'], s['w']) for s in strokes]
    a = draw(base, w)
    tries = [([], closed_in(a, ground))]
    for far in (8, 14, 22, 30):
        J = joins(strokes, far)
        tries.append((J, closed_in(draw(base + J, w), ground)))
    most = max(f.sum() for _, f in tries)
    gain = most - tries[0][1].sum() >= 40                  # gaps are closed only when that shuts in more of the symbol
    J, f = next(t for t in tries if t[1].sum() >= .9 * most) if gain else tries[0]
    solid = draw(base + J, w) | f
    sq = swept(strokes, ground)
    # a border counts for everything inside it. scribbling at one spot of it says nothing special: that edge was hard to fill, no more
    if sq and f.sum() >= 60 and f.sum() >= .5 * sq[0].sum():
        solid, sq = solid | (sq[0] & nd.binary_dilation(f, iterations=6)), None
    hatched = sq is not None
    if hatched:
        solid, J = sq[0] | a, []
    elif f.sum() < .35 * solid.sum() and (a & ground).sum() < .85 * a.sum() and fuse(solid, 6).sum() > 1.5 * solid.sum():         # a dense scribble with no clear sweeps
        hatched, solid = True, fuse(solid, 6)
    kind = 'squiggle' if hatched else 'outline' if f.sum() > .35 * solid.sum() else 'filled in' if max(s['w'] for s in strokes) >= 6 or (solid & ground).sum() > .5 * ground.sum() else 'lines'
    near = ground & (nd.distance_transform_edt(~solid) <= 6)
    p, r = (solid & ground).sum() / max(1, solid.sum()), (solid & ground).sum() / max(1, near.sum())
    exact = float(2 * p * r / (p + r)) if p + r else 0.    # how closely it follows the ink, 0 to 1
    t = 1.5 + 4.5 * (1 - exact)                            # the rougher the sketch, the softer its limits
    if sq:
        t = max(t, min(7, sq[1]['spacing'] / 4))           # wide zigzags say less exactly where the symbol ends
    far = nd.distance_transform_edt(solid) - nd.distance_transform_edt(~solid)
    if kind == 'lines':                                    # a line through the middle of a stroke: the stroke reaches some way to each side
        far, t = far + 5, max(t, 3)
    area = 1 / (1 + np.exp(-far / t))
    # the usual way: scribbling INSIDE the letter's own strokes, as if colouring it in. the scribble then stands for the full width of the
    # stroke it runs in, through the ink, and the symbol ends about where the scribble ends. the pen runs through the middle of the ink there,
    # not along its edge as in an outline
    deep = nd.distance_transform_edt(ground)
    half = float(np.percentile(deep[a], 90)) if (a & ground).any() else 0.                    # half the width of the pen stroke there
    inside = (a & ground).sum() >= max(12, .7 * a.sum()) and deep[a].mean() >= .3 * half
    if kind == 'outline' and J and not inside:              # lines that only close over wide gaps, and run in the ink: strokes, not an outline
        inside = (a & ground).sum() >= .7 * a.sum() and max(np.hypot(*(np.array(z[0]) - z[1])) for z, _ in J) > 14
    if inside:
        solid, J, kind = a, [], 'scribble inside' if sq or turning(strokes) >= 2 else 'line inside'
        reach = 1.3 * half + 1.5
        d = along(solid & ground, ground, reach + 8)
        t = 1.5
        area = np.where(ground, 1 / (1 + np.exp(-(reach - d) / t)), np.where(solid, .5, .5 * np.exp(-nd.distance_transform_edt(~solid) / 2)))
    wide_as_pen = np.zeros_like(solid)
    n, k = nd.label(f & ~a)
    for i in range(1, k + 1):
        if pen_wide(n == i):
            wide_as_pen |= n == i
    return solid, area, dict(drawn_as=kind, inside_the_ink=bool(inside), exactness=round(exact, 2), limits_soft_by=round(t, 1), gaps_closed=len(J), closing_lines=[[[round(float(v), 1) for v in p] for p in z] for z, _ in J], **(dict(squiggle=sq[1]) if sq else {})), wide_as_pen


def whose(mark, parts):
    """which shapes a mark lies on, most of it first. parts: (id, picture) of the shape asked for and of its neighbours"""
    n = max(1, int(mark.sum()))
    o = [dict(shape=i, share_of_shape=round(float((mark & a).sum() / max(1, a.sum())), 2), share_of_mark=round(float((mark & a).sum() / n), 2)) for i, a in parts]
    return sorted((r for r in o if r['share_of_mark'] >= .12 or r['share_of_shape'] >= .5), key=lambda r: -r['share_of_mark'])


def scene(drawings, ink, around=()):
    """all ink in the window. around: [(id, polygons), ...] of the neighbours. gives the picture of it all and the parts, the shape asked for (id 0) first"""
    w = wide(drawings, ink)
    parts = [(0, under(ink, w))] + [(i, under(q, w)) for i, q in around]
    return np.any([a for _, a in parts], 0), parts


def apart(strokes, ground):
    """people do not always change colour between symbols. guesses which strokes of one colour belong together: strokes that are close, that stand over
    each other, or that lie on one piece of ink stay together; a clear step to the side or to another line starts a new symbol. gives lists of stroke numbers"""
    if len(strokes) < 2:
        return [list(range(len(strokes)))]
    k, _ = nd.label(ground, np.ones((3, 3)))
    Q = [even(s['p']) for s in strokes]
    on = []
    for q in Q:
        x, y = (q + [X0, Y0]).astype(int).T
        v = k[y.clip(0, H - 1), x.clip(0, k.shape[1] - 1)]
        on.append({int(i) for i in np.unique(v[v > 0]) if (v == i).mean() > .2})
    root = list(range(len(Q)))

    def top(i):
        while root[i] != i:
            i = root[i]
        return i
    for i in range(len(Q)):
        for j in range(i):
            a, b = Q[i], Q[j]
            gap = float(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min())
            (ax, ay), (bx, by), (cx, cy), (dx, dy) = a.min(0), a.max(0), b.min(0), b.max(0)
            over = (min(bx, dx) - max(ax, cx)) / max(1, min(bx - ax, dx - cx))                 # how far they stand over each other
            level = abs((ay + by) / 2 - (cy + dy) / 2) < 60
            same_ink = bool(on[i] & on[j])
            both = bool(on[i]) and bool(on[j])
            if same_ink and gap < 34 or level and (gap < 7 or over > .3 and gap < 26 or not both and gap < 16):
                root[top(i)] = top(j)
    G = {}
    for i in range(len(Q)):
        G.setdefault(top(i), []).append(i)
    return list(G.values())


def arranged(pieces, means, S, ground):
    """for the export: the arrangements of an answer. pieces: polygons of the laid shapes; means and S: from meant and symbols_in. gives the ways (numbers:
    pieces first, then drawings), the same with names and equal weights, how much each symbol weighs, and which drawings lie on top of each other"""
    P = [under(p, ground.shape[1]) for p in pieces]
    A = P + [z[2] | z[4] for z in means]
    names = [dict(piece=n + 1) for n in range(len(P))] + [dict(drawing=s[0] + 1, part=s[1] + 1) for s in S]
    W = ways(A)
    held = [round(sum(v in w for w in W) / len(W), 3) for v in range(len(A))]
    n = len(P)
    clash = {(S[i][0], S[j][0]) for j in range(len(S)) for i in range(j) if on_top(A[n + i], A[n + j])}
    return W, [dict(weight=round(1 / len(W), 3), symbols=[names[v] for v in w]) for w in W], held, clash


def laid_over(pieces, means, S, ground, groups=()):
    """symbols that lie right on top of each other belong together in some way, also when the player did not group them. how much, from 0 to 1, comes from
    how far they coincide: a small overlap at the edge says nothing, nor does a dot on a large letter. gives [(name, name, facts), ...]"""
    A = [under(p, ground.shape[1]) for p in pieces] + [z[2] | z[4] for z in means]
    names = [dict(piece=n + 1) for n in range(len(pieces))] + [dict(drawing=s[0] + 1, part=s[1] + 1) for s in S]
    out = []
    for j in range(len(A)):
        for i in range(j):
            both, small = int((A[i] & A[j]).sum()), int(min(A[i].sum(), A[j].sum()))
            if not both or not small:
                continue
            share, same = both / small, both / int((A[i] | A[j]).sum())
            w = min(1., max(0., (np.sqrt(share * same) - .35) / .4))
            if w > 0:
                g = lambda n: {k for k, q in enumerate(groups) if names[n].get('piece') in q.get('pieces', []) or names[n].get('drawing') in q.get('drawings', [])}
                out.append((names[i], names[j], dict(weight=round(float(w), 2), share_of_smaller=round(share, 2), alike_in_place=round(same, 2), grouped_by_player=bool(g(i) & g(j)))))
    return out


def symbols_in(drawings, ink, around=(), agreed=()):
    """every colour, taken apart into the symbols it seems to hold: [(number of the drawing, part, strokes, how we know), ...]. agreed: drawings whose reading the player was shown and called correct"""
    if not drawings:
        return []
    ground, _ = scene(drawings, ink, around)
    out = []
    for n, g in enumerate(drawings):
        G = apart(g, ground)
        out += [(n, k, [g[i] for i in q], 'the player called this reading correct' if n in agreed else 'its own colour' if len(G) == 1 else 'a guess from the spacing') for k, q in enumerate(G)]
    return out


def hard(strokes, ground, parts):
    """is it hard to tell whether one colour holds one symbol or two? None if it is clear, else how it could be taken apart: lists of stroke numbers,
    or an empty list where the strokes themselves run together"""
    G = apart(strokes, ground)
    Q = [np.concatenate([even(strokes[i]['p']) for i in g]) for g in G]
    if len(G) > 1:
        far = min(float(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min()) for i, a in enumerate(Q) for b in Q[:i])
        return None if far >= 45 else G                    # a wide step to another place is plain enough
    q = Q[0]
    hit = []                                               # separate pieces of ink side by side under one colour
    for i, a in parts:
        x, y = (q + [X0, Y0]).astype(int).T
        n = a[y.clip(0, H - 1), x.clip(0, a.shape[1] - 1)]
        if n.sum() >= 6 and n.mean() >= .15:
            c = np.flatnonzero(a.any(0))
            hit.append((c[0], c[-1], a))
    side = any(min(p[1], r[1]) - max(p[0], r[0]) < .6 * min(p[1] - p[0], r[1] - r[0]) for k, p in enumerate(hit) for r in hit[:k])
    if not side and np.ptp(q[:, 0]) <= 85:
        return None
    S = {}
    if side:                                               # each stroke to the piece of ink it lies on
        for n, s in enumerate(strokes):
            x, y = (even(s['p']) + [X0, Y0]).astype(int).T
            v = [float(h[2][y.clip(0, H - 1), x.clip(0, h[2].shape[1] - 1)].mean()) for h in hit]
            if sorted(v)[-2] > .25:                        # one stroke over two pieces: it cannot be taken apart
                return []
            S.setdefault(int(np.argmax(v)), []).append(n)
    return list(S.values()) if len(S) > 1 else []


def spine(p):
    """the way a stroke runs: the line itself, or for a zigzag or squiggle its middle, found by averaging the swings out"""
    q = even(p)
    n = min(15, len(q) // 3)
    if n < 3 or turning([dict(p=p)]) < 3:
        return q
    q = np.stack([np.convolve(np.pad(q[:, k], n // 2, 'edge'), np.ones(n) / n, 'valid') for k in (0, 1)], 1)
    return even(q)


def maybe_one(drawings, ground, apart_=()):
    """the player can be wrong too. two colours whose strokes run on into each other may still be one symbol that was broken up, for instance where the ink
    has faded. this looks at the player's own strokes; whether our ink agrees is given beside it. nothing is changed, it is only noted"""
    k, _ = nd.label(ground, np.ones((3, 3)))
    L = [[spine(s['p']) for s in g] for g in drawings]
    under_ = []
    for g in drawings:
        q = (np.concatenate([even(s['p']) for s in g]) + [X0, Y0]).astype(int)
        v = k[q[:, 1].clip(0, H - 1), q[:, 0].clip(0, k.shape[1] - 1)]
        under_.append({int(i) for i in np.unique(v[v > 0]) if (v == i).mean() > .2})

    def ends(q):                                           # each end, and the way the line leaves through it
        n = max(1, min(len(q) - 1, 4))
        return [(q[0], q[0] - q[n]), (q[-1], q[-1] - q[-1 - n])] if len(q) > 1 else []
    out = []
    for i in range(len(L)):
        for j in range(i):
            both = np.concatenate(L[i] + L[j])
            if (j, i) in apart_ or np.ptp(both[:, 0]) > 80 or np.ptp(both[:, 1]) > 130:
                continue
            best = None
            for a in L[i]:
                for b in L[j]:
                    for e, u in ends(a):
                        for f, v in ends(b):
                            gap = float(np.hypot(*(e - f)))
                            c = float(np.dot(u, -v) / max(1e-6, np.hypot(*u) * np.hypot(*v)))
                            bend = float(np.degrees(np.arccos(np.clip(c, -1, 1))))
                            if (gap <= 16 and bend <= 50 or gap <= 14 and bend <= 100) and (best is None or gap + bend / 5 < best[0] + best[1] / 5):
                                best = gap, bend
            if best:
                out.append(dict(drawings=[j + 1, i + 1], gap=round(best[0], 1), bend=round(best[1]), our_ink_is_one_piece=bool(under_[i] & under_[j])))
    return out


def readings(S, joined, unclear=()):
    """the ways an answer can be taken, with weights that add up to 1. for training: use them as soft targets, never one of them as certain. S: from
    symbols_in; joined: from maybe_one. the player's own way comes first and always weighs most, but players can split one symbol into two colours,
    or draw two symbols in one. a symbol is a list of [drawing, part].
    unclear: drawings that may hold more than one symbol without a place to part them (hard gave an empty list)"""
    if not S:
        return []
    own = [[n + 1, k + 1] for n, k, _, _ in S]
    R = [(1., [[p] for p in own], 'as the player drew it')]
    split = {n + 1 for n, k, _, _ in S if k}               # one colour that we took apart by the spacing
    if split:
        agreed = any('player' in w for n, _, _, w in S if n + 1 in split)
        whole = [[p for p in own if p[0] == n] for n in sorted({p[0] for p in own})]
        w = .15 if agreed else .4
        R = [(1 - w, R[0][1], 'one colour taken apart by the spacing' + (', and the player called it correct' if agreed else ' (a guess)')), (w, whole, 'each colour is one symbol')]
    if joined:                                             # colours that run on into each other
        w = max(max(0., .45 * (1 - o['gap'] / 20) * (1 - o['bend'] / 140)) + (.1 if o['our_ink_is_one_piece'] else 0) for o in joined)
        root = {p[0]: p[0] for p in own}

        def top(i):
            while root[i] != i:
                i = root[i]
            return i
        for o in joined:
            a, b = o['drawings']
            root[top(b)] = top(a)
        G = {}
        for p in own:
            G.setdefault(top(p[0]), []).append(p)
        w = min(.45, max(.08, w))
        R = [(q * (1 - w), s, y) for q, s, y in R] + [(w, list(G.values()), 'the colours run on into each other: may be one symbol')]
    R = [dict(weight=q, why=y, symbols=s) for q, s, y in R]
    more = [p for p in own if p[0] in unclear and p[0] not in split]
    if more:
        w = .15 if all('player' in S[own.index(p)][3] for p in more) else .35
        for r in R:
            r['weight'] *= 1 - w
        R.append(dict(weight=w, why='one colour may hold more than one symbol, not known where they part', symbols=[[p] for p in own if p not in more], more_than_one=more))
    for r in R:
        r['weight'] = round(r['weight'], 2)
    return R


def alone(R, part):
    """how much weight says that this part is a whole symbol by itself"""
    return round(sum(r['weight'] for r in R if [part] in r['symbols']), 2)


def unseen(strokes, ground):
    """marks where we have no ink. the player may be showing us something we missed, so these are kept to look at, never dropped"""
    near, o = nd.binary_dilation(ground, iterations=3), []
    for n, s in enumerate(strokes):
        q = even(s['p'])
        x, y = (q + [X0, Y0]).astype(int).T
        off = 1 - float(near[y.clip(0, H - 1), x.clip(0, near.shape[1] - 1)].mean())
        if off >= .7 and (len(q) >= 4 or s['w'] >= 5):
            o.append(dict(stroke=n + 1, off_our_ink=round(off, 2), box=[round(float(v), 1) for v in (*q.min(0), *q.max(0))]))
    return o


def on_top(a, b):
    """do two symbols lie on top of each other, rather than touch? then the player offers them as alternatives. strokes are
    thin and nobody lays them exactly, so both are taken a little wider first"""
    if min(a.sum(), b.sum()) < 12 or not (np.any(a, 0) & np.any(b, 0)).any():
        return False
    a, b = nd.distance_transform_edt(~a) <= 4, nd.distance_transform_edt(~b) <= 4
    return bool((a & b).sum() >= .62 * min(a.sum(), b.sum()))


def ways(masks, most=12):
    """symbols put on top of each other are alternatives: the player is not sure and says that each could be right. gives every way to lay the
    symbols side by side without two on top of each other, as lists of numbers. all of them are equally valid"""
    n = len(masks)
    clash = [{j for j in range(n) if j != i and on_top(masks[i], masks[j])} for i in range(n)]
    out = []

    def grow(r, p, x):                                     # Bron and Kerbosch, on the pairs that go together
        if len(out) >= most:
            return
        if not p and not x:
            out.append(sorted(r))
            return
        for v in sorted(p):
            ok = set(range(n)) - clash[v] - {v}
            grow(r | {v}, p & ok, x & ok)
            p, x = p - {v}, x | {v}
    grow(set(), set(range(n)), set())
    return sorted(out) or [[]]


def meant(drawings, ink, taken=(), around=()):
    """drawings: a list of stroke lists [{'w': width, 'p': [[x, y], ...]}, ...], all on one shape; ink: polygons of the ink underneath;
    taken: polygon lists of loose shapes already laid on the ink; around: (id, polygons) of the neighbouring ink, which may be marked as well.
    gives for each drawing (drawn, area, ink, facts, added); added: ink the player outlined that we do not have"""
    if not drawings:
        return []
    ground, parts = scene(drawings, ink, around)
    R = [one(g, ground) for g in drawings]
    laid = [under(q, ground.shape[1]) for q in taken]
    spot = [r[1] >= .5 for r in R]
    out = []
    for n, (solid, area, facts, _) in enumerate(R):
        # neighbours share the ink between them; alternatives, lying on top of each other, each keep all of it. a laid shape holds its ink
        # unless a drawing clearly claims it
        others = np.max([r[1] for m, r in enumerate(R) if m != n and not on_top(spot[n], spot[m])] + [.75 * z for z in laid if not on_top(spot[n], z)] + [np.zeros_like(area)], 0)
        got = ground & (area >= .35) & (area >= others)
        k, c = nd.label(got, np.ones((3, 3)))              # crumbs at the edge are not part of it
        size = np.bincount(k.ravel())
        for q in range(1, c + 1):
            if size[q] < .04 * got.sum():
                got &= k != q
        # an outline that goes on where we have no ink: the player shows ink that has faded, or that we missed
        added = np.zeros_like(solid)
        if facts['drawn_as'] == 'outline':                 # only inside borders as wide as a pen stroke; a loose ring round a letter adds nothing
            k, c = nd.label(solid & nd.binary_dilation(R[n][3], iterations=2) & (nd.distance_transform_edt(~ground) > 1.5))
            for q in range(1, c + 1):
                r = k == q
                if r.sum() >= 25 and nd.distance_transform_edt(r).max() <= 9:       # no wider than a stroke of the pen
                    added |= r
            if added.any():                                # up to the ink that we do have
                added = nd.binary_dilation(added, iterations=2) & solid & ~ground
        rest, c = nd.label(ground & ~got, np.ones((3, 3)))   # a small tip that hangs on this symbol alone is part of it
        for q in range(1, c + 1):
            tip = rest == q
            if tip.sum() < .15 * got.sum() and others[tip].max() < .2 and (nd.binary_dilation(tip, np.ones((3, 3))) & got).any():
                got |= tip
        facts.update(on=whose(got, parts), added_area=int(added.sum()), shape_from='ink, and the outline where ink is missing' if added.any() and got.sum() >= 30 else 'the outline' if added.any() else 'ink' if got.sum() >= 30 else 'no ink of ours here: use the area only', ink_area=int(got.sum()), drawn_area=int(solid.sum()), drawn_off_ink=round(float((solid & ~ground).sum() / max(1, solid.sum())), 2))
        out.append((solid, np.round(area * 255).astype(np.uint8), got, facts, added))
    return out


def tilted(P, lo, hi, k):
    """the outline seen in perspective through its four moved corners (top left, top right, bottom right, bottom left); an even blend where they cross over"""
    a, b, c, d = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]], float) + k
    s, u, v = a - b + c - d, b - c, d - c
    e = u[0] * v[1] - v[0] * u[1]
    g, h = ((s[0] * v[1] - v[0] * s[1]) / e, (u[0] * s[1] - s[0] * u[1]) / e) if abs(e) > 1e-6 else (-9, -9)
    out = []
    for p in P:
        x, y = ((p - lo) / np.maximum(hi - lo, 1e-6)).T[:, :, None]
        if min(1, 1 + g, 1 + h, 1 + g + h) > .12:
            out.append(((b - a + g * b) * x + (d - a + h * d) * y + a) / (g * x + h * y + 1))
        else:
            out.append((1 - x) * (1 - y) * a + x * (1 - y) * b + x * y * c + (1 - x) * y * d)
    return out


def points(d, q=None):
    """an outline, moved, turned and resized as the player left it"""
    P = [np.array([list(map(float, z.split())) for z in p.split('L')]) for p in d.replace('Z', '').split('M') if p]
    if q:
        A = np.concatenate(P)
        c, r = (A.min(0) + A.max(0)) / 2, np.deg2rad(q.get('r', 0))
        if q.get('k'):                                     # corners pulled by themselves: the shape tilts in perspective
            P = tilted(P, A.min(0), A.max(0), np.array(q['k'], float))
        T = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]) @ np.diag([q.get('sx', 1), q.get('sy', 1)])
        P = [(p - c) @ T.T + c + [q['x'], q['y']] for p in P]
    return P


HUES = '#2864eb', '#e12828', '#14a03c', '#be28be', '#e68c00', '#0c8f9c', '#7a5a12'


def doubt(solid, whole, ground, on, kind, own, like=None):
    """does a mark look wrong, or partly wrong? gives reasons, the weightiest first; none when it looks right. solid: what was drawn or laid; whole: the ink
    taken for it; on: the shapes it lies on; own: ink of the shape asked for; like: how near the symbol comes to any in the book, 0 to 1"""
    why, hit = [], float((solid & ground).sum() / max(1, solid.sum()))
    low, half = (.18, .3) if kind == 'squiggle' else (.25, .5) if kind != 'piece' else (.3, .55)       # a loose zigzag covers much paper on purpose
    if whole.sum() < 20 or hit < low:
        why.append('beside')
    elif hit < half:
        why.append('partly beside')
    share = {r['shape']: r['share_of_mark'] for r in on}
    if share.get(0, 0) >= .2 and any(k and v >= .25 for k, v in share.items()):
        why.append('next letter')
    if like is not None and like < .6 and 'beside' not in why:
        why.append('unknown')
    return why


def review(answer, ink, lib, around=(), likeness=None):
    """what the game shows on Review: for every piece and drawing the ink it takes, and for drawings the soft area too, as small grey pictures.
    ink: the outline of the shape; lib: loose shape -> outline"""
    def png(a):
        b = io.BytesIO()
        Image.fromarray(a).save(b, 'PNG')
        return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()
    def letter(m):
        """the whole letter as one smooth shape, and the border round it, three dots to a unit"""
        z = nd.gaussian_filter(nd.zoom(nd.binary_closing(np.pad(m, 3), iterations=2)[3:-3, 3:-3].astype(np.float32), 3, order=1), 1.8) > .5
        e = nd.binary_dilation(z, iterations=2) & ~nd.binary_erosion(z, iterations=1)
        return dict(shape=png(z.astype(np.uint8) * 255), edge=png(e.astype(np.uint8) * 255))
    gs, ps = answer.get('drawings', []), answer.get('pieces', [])
    for g in gs:
        for s in g['strokes']:
            if not 0 < s['w'] < 200 or not s['p'] or max(abs(v) for p in s['p'] for v in p) > 2000 or len(s['p']) > 20000:
                raise ValueError('out of bounds')
    P = points(ink)
    laid = [points(lib[q['i']], q) for q in ps]
    around = [(i, points(q)) for i, q in around]
    S = symbols_in([g['strokes'] for g in gs], P, around, {n for n, g in enumerate(gs) if g.get('ok')})
    R = meant([s[2] for s in S], P, laid, around)
    ground, parts = scene([g['strokes'] for g in gs], P, around)
    own = parts[0][1]
    ask = [dict(drawing=n, split=h) for n, g in enumerate(gs) if not g.get('ok') for h in [hard(g['strokes'], ground, parts)] if h is not None]
    out, full, taken = [], [], np.zeros_like(ground)
    for q, z in zip(ps, laid):
        z = under(z, ground.shape[1])                      # a laid shape is read as the shape it is
        got = z & ground
        full.append(z)
        taken |= got
        out.append(dict(kind='piece', color=q['color'], group=q.get('g', 0), some=bool(got.any()), **letter(z)))
    for n, (q, z) in enumerate(zip(ps, laid)):
        z = under(z, ground.shape[1])
        why = [] if q.get('ok') else doubt(z, z & ground, ground, whose(z & ground, parts), 'piece', own)
        if why:
            ask.append(dict(piece=n, why=why))
    used, spare = {g['color'] for g in gs} | {q['color'] for q in ps}, []
    for (n, k, _, _), (_, area, got, f, added) in zip(S, R):
        g = gs[n]
        if k and not spare:
            spare = [c for c in HUES if c not in used] or list(HUES)
        taken |= got
        full.append(got | added)
        if not g.get('ok') and not k and not any(q.get('drawing') == n for q in ask):
            m = got | added
            why = doubt(R[len(full) - 1 - len(ps)][0], m, ground | added, f['on'], f['drawn_as'], own, likeness(m) if likeness and m.sum() >= 20 else None)
            if why:
                ask.append(dict(drawing=n, why=why))
        out.append(dict(kind=f['drawn_as'], color=spare.pop(0) if k else g['color'], guess=bool(k), group=g.get('g', 0), some=f['shape_from'] != 'no ink of ours here: use the area only', added=bool(added.any()), **letter(got | added)))
    return dict(x=-X0, y=-Y0, w=ground.shape[1], h=H, left=round(1 - float((taken & own).sum() / max(1, own.sum())), 2), symbols=out, ways=ways(full), ask=ask)
