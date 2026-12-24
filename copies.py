"""every piece of ink of a book: which symbol it is a copy of, where it stands on the page, and what the cribs (printed editions, other transcriptions) read there.
and what the player adds: each drawing joins the symbol that it is near enough to, or becomes a new symbol. cribs are only shown; nothing here ever changes them"""
import base64, collections, io, json, os, sqlite3, threading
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
    def __init__(self, db, pages, near, meant, alphabet=None, answers=None, answer=None, master=None):
        """answers: gives [(number, shape, answer), ...], the latest of every shape; answer: gives (shape, answer) for a number; near, meant: the two modules"""
        self.db, self.pages, self.A, self.answers, self.near, self.meant, self.answer = db, pages, alphabet, answers, near, meant, answer
        if alphabet:
            alphabet.lost = self.again
        self.lock, self.open, self.seen, self.mine = threading.RLock(), collections.OrderedDict(), None, []
        a = dict(self.ask('select name, value from about'))
        self.cribs, self.cut = json.loads(a.get('cribs', '[]')), float(a.get('cut', .7))
        self.drawn, self.M = {}, None
        if master:
            from master import Master
            self.M = Master(master, self, borders)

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
            self.drawn, self.seen = {}, None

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
            if key == self.seen:
                return self.mine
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
            self.seen, self.mine = key, E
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
        src = [dict(who='All', copies=len(copies), said=count([a for d in read.values() for a in d.values()] + [e[3] for e in E if e[4] != 'ink' and e[3]]))]
        for w, _ in ([('Reference', 0)] if any('Reference' in d for d in read.values()) else []) + self.cribs:
            v = [d[w] for d in read.values() if w in d]
            src.append(dict(who=w, copies=len(v), said=count(v)))
        src.append(dict(who='You', copies=len(E), said=count([e[3] for e in E if e[3]])))
        if who == 'You':
            L = []
            for _, i, d, a, how in E:
                r = self.row(i)
                L.append(dict(id=i, gone=bool(self.M and i in self.M.gone), line=r['line'], k=r['k'], w=r['w'], d=r['d'], over=d, how=how, photo=r['x'] is not None, read={'You': a} if a else {}))
        else:
            c = [z for z in copies if who == 'All' or who in read.get(z[0], {})]
            c.sort(key=lambda z: (-len(read.get(z[0], {})), z[0]))
            L = [dict(id=i, line=l, k=k, w=w, d=d, photo=bool(p), read=read.get(i, {})) for i, l, k, w, d, p in c]
        n = self.A.at.get(s)
        return dict(symbol=self.A.rows[n] if n is not None else None, sources=src, total=len(L), copies=L[at:at + 24], window=[LEFT, TOP, WIDE, HIGH])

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
