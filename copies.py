"""every piece of ink of a book: which symbol it is a copy of, where it stands on the page, and what the cribs (printed editions, other transcriptions) read there.
and what the player adds: each drawing joins the symbol that it is near enough to, or becomes a new symbol. cribs are only shown; nothing here ever changes them"""
import base64, collections, io, json, math, os, sqlite3, threading, time
import numpy as np
from PIL import Image
LEFT, TOP, WIDE, HIGH = 105, -112, 210, 194                    # the window round a copy, 100 to a line pitch
IMAGES = '.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff', ''


def borders(a):
    """the borders of a mask as polygons: the edges between ink and paper, followed round and smoothed a little"""
    a = np.pad(a.astype(bool), 1)
    nxt = collections.defaultdict(list)
    for dy, dx, p, q in ((-1, 0, (0, 0), (1, 0)), (0, 1, (1, 0), (1, 1)), (1, 0, (1, 1), (0, 1)), (0, -1, (0, 1), (0, 0))):
        for y, x in zip(*np.nonzero(a & ~np.roll(a, (-dy, -dx), (0, 1)))):
            nxt[int(x) + p[0], int(y) + p[1]].append((int(x) + q[0], int(y) + q[1]))
    out = []
    while nxt:
        s = p = next(iter(nxt))
        L = []
        while p in nxt:
            L.append(p)
            q = nxt[p].pop()
            if not nxt[p]:
                del nxt[p]
            p = q
        if len(L) > 14:
            v = np.array(L, float) - 1.5
            v = sum(np.roll(v, k, 0) for k in (-2, -1, 0, 1, 2)) / 5
            out.append(v[::3])
    return out


class Copies:
    def __init__(self, db, pages, near, meant, alphabet=None, answers=None, answer=None, master=None, who=None):
        """answers: gives [(number, shape, answer), ...], the latest of every shape; answer: gives (shape, answer) for a number; near, meant: the two modules"""
        self.db, self.pages, self.A, self.answers, self.near, self.meant, self.answer = db, pages, alphabet, answers, near, meant, answer
        if alphabet:
            alphabet.lost = self.again
        self.lock, self.open, self.seen, self.mine = threading.RLock(), collections.OrderedDict(), {}, {}
        self.who = who or (lambda: '')                       # the person who is asking: '' is the owner
        if alphabet:
            alphabet.me = self.who
        a = dict(self.ask('select name, value from about'))
        self.cribs, self.cut = json.loads(a.get('cribs', '[]')), float(a.get('cut', .7))
        self.drawn, self.M, self.scale = {}, None, None
        if master:
            from master import Master
            self.M = Master(master, self, borders)
            self.gone_by = {}
            c = self.M.open()
            c.execute('create table if not exists apart(n integer primary key autoincrement, who text, copy integer, sym integer, at text, out integer)')
            c.commit()
            for w, i, s in c.execute('select who, copy, sym from apart where n in (select max(n) from apart group by who, copy, sym) and out=1'):
                self.gone_by.setdefault(w, set()).add((i, s))
            c.close()
            if alphabet:
                alphabet.less = lambda s: sum(1 for _, z in self.gone_by.get(self.who(), ()) if z == s)

    def ask(self, q, v=()):
        c = sqlite3.connect(f'file:{self.db}?mode=ro', uri=True, timeout=20)
        try:
            return c.execute(q, v).fetchall()
        finally:
            c.close()

    def row(self, i):
        """a copy as it stands now, with the corrections of master mode"""
        if self.M and int(i) in self.M.rows:
            return self.M.rows[int(i)]
        return self.first(i)

    def first(self, i):
        """a copy as the computer took it from the page"""
        r = self.ask('select id, sym, side, line, k, n, x, base, pitch, w, d from copy where id=?', (int(i),))
        return dict(zip('id sym side line k n x base pitch w d'.split(), r[0])) if r else None

    def lines(self, r):
        """the lines above and below a copy: name, and how far away their writing line is, 100 to a line pitch"""
        o = dict(above=(None, -100.), below=(None, 100.))
        if r['base'] is None:
            return o
        by = collections.defaultdict(list)
        for l, x, b in self.ask('select line, x, base from copy where side=? and base between ? and ? and x between ? and ? and line<>?',
                                (r['side'], r['base'] - 1.9 * r['pitch'], r['base'] + 1.9 * r['pitch'], r['x'] - 4 * r['pitch'], r['x'] + 4 * r['pitch'], r['line'])):
            by[l].append(b)
        for l, v in by.items():
            dy = (float(np.median(v)) - r['base']) * 100 / r['pitch']
            k = 'above' if dy < 0 else 'below'
            if 45 < abs(dy) and (o[k][0] is None or abs(dy) < abs(o[k][1])):
                o[k] = l, round(dy, 1)
        return o

    def changed(self):
        """after a correction: what drawings stand for is worked out again"""
        with self.lock:
            self.drawn, self.seen = {}, {}

    # ---- the photograph
    def page(self, s):
        with self.lock:
            if s not in self.open:
                f = next(f for f in (os.path.join(self.pages, s + e) for e in IMAGES) if os.path.isfile(f))
                self.open[s] = Image.open(f).convert('RGB')
                while len(self.open) > 5:
                    self.open.popitem(last=False)
            self.open.move_to_end(s)
            return self.open[s]

    def photo(self, i, box=None, dots=2.):
        """the paper round a copy. box: x, y, width, height in units of the shape"""
        r = self.row(i)
        if not r or r['x'] is None:
            return None
        b = io.BytesIO()
        self.look(r, box or (-LEFT, TOP, r['w'] + WIDE, HIGH), dots).save(b, 'WEBP', quality=62)
        return b.getvalue()

    def look(self, r, box, dots):
        x, y, w, h = box
        s = r['pitch'] / 100
        a = r['x'] + x * s, r['base'] + y * s, r['x'] + (x + w) * s, r['base'] + (y + h) * s
        return self.page(r['side']).transform((round(w * dots), round(h * dots)), Image.EXTENT, a, Image.BICUBIC, fillcolor=(236, 233, 226))

    def around(self, i, top=-120, low=95):
        """the other ink in the window of a copy"""
        r, o = self.row(i), []
        if not r or r['x'] is None:
            return o
        s = 100 / r['pitch']
        L = self.ask('select id, line, x, base, pitch, w, d from copy where side=? and id<>? and base between ? and ? and x between ? and ?',
                     (r['side'], r['id'], r['base'] - 2.6 * r['pitch'], r['base'] + 2.6 * r['pitch'], r['x'] - 5 * r['pitch'], r['x'] + (r['w'] / 100 + 1.2) * r['pitch']))
        if self.M:
            L = [z for z in L if z[0] not in self.M.fix] + [tuple(v[q] for q in ('id', 'line', 'x', 'base', 'pitch', 'w', 'd')) for v in self.M.rows.values() if v['side'] == r['side'] and v['id'] != r['id'] and v['base'] is not None]
        for j, l, x, b, p, w, d in L:
            dx, dy = (x - r['x']) * s, (b - r['base']) * s
            if dx > r['w'] + 95 or dx + w < -95:
                continue
            P = [[(u + dx, v + dy) for u, v in q] for q in self.near.absolute(d)]
            h = [v for q in P for _, v in q]
            if h and max(h) > top and min(h) < low:
                o.append([j, l, self.write(P)])
        return o

    @staticmethod
    def write(P):
        return ''.join('M' + 'L'.join(f'{x:.0f} {y:.0f}' for x, y in q) + 'Z' for q in P if len(q) > 2)

    # ---- what the player did
    def outlines(self, i, a):
        """the symbols that the drawings of one answer stand for: [(part, polygons, typed letter)]"""
        r = self.row(i)
        G = a.get('drawings') or []
        if not r or not G:
            return []
        m = self.meant
        P, near = m.points(r['d']), [(j, m.points(d)) for j, _, d in self.around(i)]
        S = m.symbols_in([g['strokes'] for g in G], P, near, {n for n, g in enumerate(G) if g.get('ok')})
        o = []
        for k, ((n, part, *_), z) in enumerate(zip(S, m.meant([s[2] for s in S], P, [], near)), 1):
            q = z[2] | z[4]
            if q.sum() < 30:
                q = z[0]
            L = [[(float(x) - m.X0, float(y) - m.Y0) for x, y in c] for c in borders(q)]
            if L:
                o.append((k, L, (G[n].get('text') or '') if not part else ''))
        return o

    def own(self):
        """goes through the answers again when there are new ones: [(symbol, shape, outline there, letter, how)]"""
        L = self.answers()
        key = [n for n, _, _ in L]
        with self.lock:
            if key == self.seen.get(self.who()):
                return self.mine[self.who()]
            E = []
            for n, i, a in L:
                r = self.row(i)
                if not r:
                    continue
                typed = a.get('text') or ''
                E.append((r['sym'], i, '', typed or a.get('letters') or '', 'ink'))
                for q in a.get('pieces') or []:
                    if int(q['i']) in self.A.at:
                        P = self.meant.points(self.write(self.near.absolute(self.A.rows[self.A.at[int(q['i'])]][5])), q)
                        E.append((int(q['i']), i, self.write(P), q.get('l') or '', 'piece'))
                if n not in self.drawn:
                    try:
                        self.drawn[n] = [(self.place(n, k, P, t), P, t) for k, P, t in self.outlines(i, a)]
                    except Exception:
                        self.drawn[n] = []
                E += [(s, i, self.write(P), t, 'drawing') for s, P, t in self.drawn[n]]
            self.A.show({s for s, _, _, _, how in E if how == 'drawing' and s < 0} | {v['sym'] for v in (self.M.rows.values() if self.M else ()) if v['sym'] < 0})
            if self.M:
                self.M.count()
            self.seen[self.who()], self.mine[self.who()] = key, E
            return E

    def place(self, n, k, P, t):
        """the symbol that a drawing belongs to; when it is near to none, it opens one"""
        x0 = min(x for q in P for x, _ in q)
        P = [[(x - x0, y) for x, y in q] for q in P]
        s, v = self.A.nearest(P)
        j = -(n * 100 + k)
        z = self.M and self.M.kept(j)
        if z or v < self.cut:
            P, t = z or (P, t)
            if self.M and not z:
                self.M.keep(j, P, t)
            return self.A.add([j, 'yours', 1, t, round(max(x for q in P for x, _ in q)), self.write(P)], P)
        return s

    def was_drawn(self, i):
        """the outline of a symbol that a drawing opened, from its number: polygons and typed letter"""
        if int(i) <= -2_000_000_000:                         # opened by a correction
            return self.M.was(i) if self.M else None
        z = self.M and self.M.kept(int(i))                   # as it was when it was drawn, whatever became of the ink since
        if z:
            return z
        n, k = divmod(-int(i), 100)
        z = self.answer(n) if i < 0 and self.answer else None
        for q, P, t in self.outlines(*z) if z else ():
            if q == k:
                x0 = min(x for u in P for x, _ in u)
                return [[(x - x0, y) for x, y in u] for u in P], t

    def again(self, i):
        z = self.was_drawn(i)
        if z:
            self.A.add([i, 'yours' if i > -2_000_000_000 else 'corrected', 1 if i > -2_000_000_000 else 0, z[1], round(max(x for u in z[0] for x, _ in u)), self.write(z[0])], z[0], seen=False)

    # ---- the page of one symbol
    def symbol(self, q):
        s, who, at = int(q['sym']), q.get('who', 'All'), int(q.get('at', 0))
        if q.get('copy'):                                    # asked for by one of its copies, as the shapes of the wheel are
            s = (self.row(s) or dict(sym=s))['sym']
        E = [e for e in self.own() if e[0] == s]
        R = self.ask('select r.id, r.who, r.reading from crib r join copy c on c.id=r.id where c.sym=?', (s,))
        read = collections.defaultdict(dict)
        for i, w, a in R:
            read[i][w] = a
        for _, i, _, a, how in E:
            if how == 'ink' and a:
                read[i]['You'] = a
        copies = self.ask('select id, line, k, w, d, x is not null from copy where sym=?', (s,))
        out = {i for i, z in self.gone_by.get(self.who(), ()) if z == s} if self.M else set()
        if self.M:                                            # as the corrections of master mode leave it
            copies = [z for z in copies if z[0] not in self.M.fix]
            for v in self.M.rows.values():
                if v['sym'] == s:
                    copies.append((v['id'], v['line'], v['k'], v['w'], v['d'], v['x'] is not None))
                    for w, a in self.ask('select who, reading from crib where id=?', (v['id'],)):
                        read[v['id']][w] = a
                    if v.get('reading'):
                        read[v['id']]['Reference'] = v['reading']
            left = {z[0] for z in copies}
            for i in [i for i in read if i not in left and 'You' not in read[i]]:
                del read[i]
        count = lambda z: collections.Counter(z).most_common(8)
        aside = [z for z in copies if z[0] in out]            # what this person took out of the symbol
        copies = [z for z in copies if z[0] not in out]
        for i in out:
            read.pop(i, None)
        src = [dict(who='All', copies=len(copies), said=count([a for d in read.values() for a in d.values()] + [e[3] for e in E if e[4] != 'ink' and e[3]]))]
        for w, _ in ([('Reference', 0)] if any('Reference' in d for d in read.values()) else []) + self.cribs:
            v = [d[w] for d in read.values() if w in d]
            src.append(dict(who=w, copies=len(v), said=count(v)))
        src.append(dict(who='You', copies=len(E) + len(aside), said=count([e[3] for e in E if e[3]])))
        if who == 'You':
            L = []
            for _, i, d, a, how in E:
                r = self.row(i)
                L.append(dict(id=i, gone=bool(self.M and i in self.M.gone), line=r['line'], k=r['k'], w=r['w'], d=r['d'], over=d, how=how, photo=r['x'] is not None, read={'You': a} if a else {}))
            L += [dict(id=i, line=l, k=k, w=w, d=d, photo=bool(p), out=True, read={}) for i, l, k, w, d, p in aside]
        else:
            c = [z for z in copies if who == 'All' or who in read.get(z[0], {})]
            c.sort(key=lambda z: (-len(read.get(z[0], {})), z[0]))
            L = [dict(id=i, line=l, k=k, w=w, d=d, photo=bool(p), read=read.get(i, {})) for i, l, k, w, d, p in c]
        n = self.A.at.get(s)
        return dict(symbol=self.A.view(self.A.rows[n]) if n is not None else None, stats=self.stats(s) if who == 'All' and not at else None, sources=src, total=len(L), copies=L[at:at + 24], window=[LEFT, TOP, WIDE, HIGH])

    def stats(self, s):
        """the measures of one symbol, each with the share of like symbols that lie below it, and its neighbours in the text and in shape"""
        A, n = self.A, self.A.at.get(s)
        if n is None:
            return None
        if self.scale is None:                                # symbols that come back are compared with each other, those that stand once likewise
            try:
                self.scale = {q[0]: q[1:] for q in self.ask('select sym, confidence, cruciality, influence, others from stat')}
            except sqlite3.OperationalError:                  # a project made before there were measures
                self.scale = {}
            self.sorted = {(m, k): np.sort([v[k] for i, v in self.scale.items() if v[k] is not None and i in A.at and (A.rows[A.at[i]][2] > 1) == m]) for m in (False, True) for k in range(3)}
        many, v, out = A.rows[n][2] > 1, self.scale.get(s), []
        for k, name in enumerate(('confidence', 'cruciality', 'influence')):
            if v and v[k] is not None:
                q = self.sorted[many, k]
                out.append(dict(name=name, value=v[k], above=round(100 * float(np.searchsorted(q, v[k])) / max(1, len(q))), average=round(float(np.mean(q)), 4)))
        pages, lines = self.ask('select count(distinct side), count(distinct line) from copy where sym=?', (s,))[0]
        total = self.ask('select count(*) from copy')[0][0]
        rank = 1 + sum(1 for r in A.rows if r[2] > A.rows[n][2])
        big = lambda i: i in A.at and i != s and (lambda q: q[4] >= 12 or max(y for p in self.near.absolute(q[5]) for _, y in p) - min(y for p in self.near.absolute(q[5]) for _, y in p) >= 22)(A.rows[A.at[i]])
        beside = {}
        for name, d in (('before', -1), ('after', 1)):         # specks between the letters are passed over
            L = self.ask('select n.sym, count(*) from copy c join copy n on n.line=c.line and n.k=c.k+? where c.sym=? group by n.sym order by 2 desc limit 40', (d, s))
            beside[name] = [[A.rows[A.at[i]], c] for i, c in L if big(i)][:6]
        P = self.near.absolute(A.rows[n][5])
        like = A.like(P)[2]
        alike = [[A.rows[k], round(100 * float(like[k]))] for k in map(int, np.argsort(-like, kind='stable')[:60]) if k != n and not A.off(k) and A.rows[k][2] > 1][:6]
        same = [r[2] for r in A.rows if (r[2] > 1) == many]
        return dict(measures=out, used_average=round(sum(same) / max(1, len(same)), 1), pages=pages, lines=lines, share=round(100 * A.rows[n][2] / max(1, total), 2), rank=rank, others=json.loads(v[3]) if v and v[3] else [], alike=alike, **beside)

    def apart(self, copy, sym, out):
        """somebody says that a copy does not belong to a symbol, or takes that back. it counts for them alone; all votes are kept for the weighing"""
        r = self.row(copy)
        if not self.M or not r or r['sym'] != sym:
            raise ValueError
        w = self.who()
        with self.lock:
            c = self.M.open()
            with c:
                c.execute('insert into apart(who, copy, sym, at, out) values(?,?,?,?,?)', (w, copy, sym, time.strftime('%Y-%m-%dT%H:%M:%S%z'), int(bool(out))))
            c.close()
            (set.add if out else set.discard)(self.gone_by.setdefault(w, set()), (copy, sym))
        return dict(out=bool(out), symbol=self.A.view(self.A.rows[self.A.at[sym]]))

    def votes(self):
        """for the export: every copy that somebody took out of its symbol, by how many, and how many worked on that very copy without doing so"""
        c = self.M.open()
        L = c.execute('select who, copy, sym, at from apart where n in (select max(n) from apart group by who, copy, sym) and out=1').fetchall()
        c.close()
        by = collections.defaultdict(list)
        for w, i, s, at in L:
            by[i, s].append((w, at))
        return by

    def lens(self, s, full=False):
        """how a symbol looks when all its copies are laid on each other: where they stand on the line, their shape, their form in numbers, and its place among all symbols"""
        A, n, S = self.A, self.A.at.get(s), self.near.S
        if n is None:
            return None
        L = self.ask('select d, id, line, x is not null from copy where sym=? order by id', (s,)) or [(A.rows[n][5], s, '', 0)]
        L = [L[k] for k in np.unique(np.linspace(0, len(L) - 1, min(160, len(L))).astype(int))]
        shape, place, mid, each = np.zeros((64, 64)), np.zeros((64, 64)), [], []
        if full:                                              # the outlines themselves, for the large view
            return dict(outlines=[[i, l, bool(x), self.write(self.near.absolute(d))] for d, i, l, x in L])
        for d, *_ in L:
            P = self.near.absolute(d)
            a, c = self.near.picture(P)
            shape += a
            mid.append(c)
            each.append(a)
            k = int(round(c * S))                             # the same picture at its height on the line; the middle of the window is the middle of the line
            b = np.roll(a, k, 0) if abs(k) < 40 else np.zeros_like(a)
            place += b
        code = lambda m: base64.b64encode(np.round(255 * m / len(L)).astype(np.uint8).tobytes()).decode()
        many = np.array([r[2] > 1 for r in A.rows]) == (A.rows[n][2] > 1)
        many[[k for k in range(A.first, len(many))]] = False
        def words(f):
            return dict(width=f[7] / S, height=f[8] / S, lean=-math.degrees(math.atan(f[2] * f[0] / max(f[1], .1))), fullness=100 * f[9], place=f[10] * 8, spread_across=f[0] / S, spread_down=f[1] / S,
                        skew_across=f[3], skew_down=f[4], kurtosis_across=f[5], kurtosis_down=f[6])
        mean = self.near.form(np.stack(each), mid).mean(0)
        if not hasattr(self, 'plane'):                        # all symbols that come back, spread out by form so that like ones lie together
            k = np.array([r[2] > 1 for r in A.rows[:A.first]])
            Z = (A.F[:A.first] - A.F[:A.first][k].mean(0)) / A.dev
            w = np.clip(Z[k], -3, 3)
            self.plane = np.linalg.svd(w - w.mean(0), full_matrices=False)[2][:2], A.F[:A.first][k].mean(0)
        axes, at = self.plane
        xy = lambda f: np.clip((f - at) / A.dev, -3, 3) @ axes.T
        common = [k for k in range(min(A.first, 1400)) if A.rows[k][2] > 1 and k != n and not A.off(k)]
        Q = xy(A.F[common]) if common else np.zeros((0, 2))
        me = xy(A.F[n])
        order = np.argsort(((Q - me) ** 2).sum(1)) if len(Q) else []
        r2 = lambda v: [round(float(q), 2) for q in v]
        return dict(copies=len(L), shape=code(shape), space=code(place), here={k: round(float(v), 2) for k, v in words(mean).items()}, average={k: round(float(v), 2) for k, v in words(A.F[many].mean(0) if many.any() else mean).items()},
                    varies=round(float(np.std(mid)), 1), map=dict(me=r2(me), dots=[r2(q) for q in Q], ids=[A.rows[k][0] for k in common], near=[[A.rows[common[k]], r2(Q[k])] for k in [order[j] for j in (3, 8, 15, 25, 38, 55, 78, 105, 140, 185, 240, 310, 390, 480, 590, 720, 860, 1010, 1180, 1350) if j < len(order)]]))

    # ---- working on any copy
    def shape(self, i):
        """a copy as a shape to solve, with the symbols that come nearest as ready shapes"""
        r = self.row(i)
        if not r or r['x'] is None:
            return None
        P = self.near.absolute(r['d'])
        A, c = self.near.picture(P)
        s = self.A.score([dict(m=base64.b64encode(np.packbits(A.reshape(-1)).tobytes()).decode(), cy=c, w=1, v={})])
        n = self.A.at.get(r['sym'])
        mid, p, rows = r['w'] / 2, [], []
        for k in np.argsort(-s, kind='stable')[:200]:
            z = self.A.rows[k]
            if self.A.off(k) or z[0] == i:
                continue
            q = np.concatenate([np.array(u) for u in self.near.absolute(z[5])])
            lo, hi = q.min(0), q.max(0)
            p += [z[0], int(round(100 * min(1, float(s[k])))), int(round(mid - (lo[0] + hi[0]) / 2)), int(round(c - (lo[1] + hi[1]) / 2))]
            rows.append(z)
            if len(rows) == 24:
                break
        return dict(shape=[r['id'], self.A.rows[n][2] if n is not None else 1, r['w'], r['d'], p, [-95, -120, r['w'] + 190, 215], [None, None, None], (self.A.rows[n][1] if n is not None else '') or ''],
                    symbols=rows, line=r['line'], place=r['k'], first=(self.first(i) or r)['d'], gone=bool(self.M and i in self.M.gone))

    def meta(self, i):
        r = self.row(i)
        return r and dict(leaf=r['side'], side=r['side'], page=r['side'], line=r['line'], place_in_line=r['k'], shapes_in_line=r['n'], line_pitch=r['pitch'], symbol=r['sym'],
                          box_on_scan=None if r['x'] is None else [round(r['x']), round(r['base'] - r['pitch']), round(r['x'] + r['w'] * r['pitch'] / 100), round(r['base'] + .7 * r['pitch'])])
