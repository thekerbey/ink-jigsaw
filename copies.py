"""every piece of ink of a book: which symbol it is a copy of, where it stands on the page, and what the cribs (printed editions, other transcriptions) read there.
and what the player adds: each drawing joins the symbol that it is near enough to, or becomes a new symbol. cribs are only shown; nothing here ever changes them"""
import base64, collections, hashlib, io, json, math, os, sqlite3, threading, time
import numpy as np
from PIL import Image
LEFT, TOP, WIDE, HIGH = 105, -112, 210, 194                    # the window round a copy, 100 to a line pitch
TEAM = 3_000_000_000                                          # the groups that people make are the symbols below minus this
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
            alphabet.me, alphabet.owns = self.who, self.owns
            alphabet.less = lambda s: self.net.get(self.who(), {}).get(s, 0)
        self.net, self.gone_by, self.teams = {}, {}, {}      # by person: copies fewer of a symbol; {copy: (its symbol, where they put it)}. teams: {number: (who, their how-manieth, width, outline)}
        a = dict(self.ask('select name, value from about'))
        self.cribs, self.cut = json.loads(a.get('cribs', '[]')), float(a.get('cut', .7))
        self.drawn, self.drafts, self.M, self.scale, self.sorted, self.spread = {}, {}, None, None, None, None
        threading.Thread(target=self.vary, daemon=True).start()
        if master:
            from master import Master
            self.M = Master(master, self, borders)
            c = self.M.open()
            c.execute('create table if not exists apart(n integer primary key autoincrement, who text, copy integer, sym integer, at text, out integer)')
            if 'goal' not in [r[1] for r in c.execute('pragma table_info(apart)')]:
                c.execute('alter table apart add column goal integer')
            c.execute('create table if not exists team(n integer primary key autoincrement, who text, k integer, w real, d text, at text)')
            c.commit()
            self.teams = {-(TEAM + n): (w, k, wd, d) for n, w, k, wd, d in c.execute('select n, who, k, w, d from team')}
            for w, i, s, g in c.execute('select who, copy, sym, goal from apart where n in (select max(n) from apart group by who, copy) and out=1'):
                self.gone_by.setdefault(w, {})[i] = s, g
            c.close()
            if alphabet:
                self.kin_load()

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
            self.drawn, self.seen, self.drafts = {}, {}, {}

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
            if L and k < 100:                                 # the number of a drawn symbol has two places for the part
                o.append((k, L, (G[n].get('text') or '') if not part else ''))
        return o

    def own(self):
        """goes through the answers again when there are new ones: [(symbol, shape, outline there, letter, how)]"""
        L = self.answers()
        key = [n for n, _, _ in L]
        if key != self.seen.get(self.who()):                  # the slow part, before anybody has to wait for it
            for n, i, a in L:
                if n not in self.drawn and n not in self.drafts and self.row(i):
                    try:
                        self.drafts[n] = self.outlines(i, a)
                    except Exception:
                        self.drafts[n] = []
            for g in [g for g, z in list(self.teams.items()) if z[0] == self.who()]:
                self.A.find(g)
        with self.lock:
            if key == self.seen.get(self.who()):
                return self.mine[self.who()]
            E = []
            for n, i, a in L:
                r = self.row(i)
                if not r:
                    continue
                typed = a.get('text') or ''
                at = self.stands(r)
                E.append((r['sym'] if at is None else at, i, '', typed or a.get('letters') or '', 'ink'))
                for q in a.get('pieces') or []:
                    if int(q['i']) in self.A.at:
                        P = self.meant.points(self.write(self.near.absolute(self.A.rows[self.A.at[int(q['i'])]][5])), q)
                        E.append((int(q['i']), i, self.write(P), q.get('l') or '', 'piece'))
                if n not in self.drawn:
                    try:
                        self.drawn[n] = [(self.place(n, k, P, t), P, t) for k, P, t in (self.drafts.pop(n) if n in self.drafts else self.outlines(i, a))]
                    except Exception:
                        self.drawn[n] = []
                E += [(s, i, self.write(P), t, 'drawing') for s, P, t in self.drawn[n]]
            teams = {g for g, z in self.teams.items() if z[0] == self.who()}
            for g in teams:
                self.A.find(g)
            self.A.show(teams | {s for s, _, _, _, how in E if how == 'drawing' and s < 0} | {v['sym'] for v in (self.M.rows.values() if self.M else ()) if v['sym'] < 0})
            if self.M:
                self.M.count()
                self.tally()
            self.seen[self.who()], self.mine[self.who()] = key, E
            return E

    def place(self, n, k, P, t):
        """the symbol that a drawing belongs to; when it is near to none, it opens one"""
        x0 = min(x for q in P for x, _ in q)
        P = [[(x - x0, y) for x, y in q] for q in P]
        s, v = self.A.nearest(P)
        j = -(n * 100 + k)
        z = self.M and self.M.kept(j)
        if z or v < self.cut and (not self.who() or len(self.A.shown.get(self.who(), ())) < 600):
            P, t = z or (P, t)
            if self.M and not z:
                self.M.keep(j, P, t)
            return self.A.add([j, 'yours', 1, t, round(max(x for q in P for x, _ in q)), self.write(P)], P)
        return s

    def was_drawn(self, i):
        """the outline of a symbol that a drawing opened, from its number: polygons and typed letter"""
        if int(i) <= -TEAM:                                  # a group that somebody made
            z = self.teams.get(int(i))
            return z and (self.near.absolute(z[3]), '')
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
            self.A.add([i, 'yours' if i > -2_000_000_000 else str(self.teams[i][1]) if i <= -TEAM else 'corrected', 1 if i > -2_000_000_000 else 0, z[1], round(max(x for u in z[0] for x, _ in u)), self.write(z[0])], z[0], seen=False)

    # ---- the page of one symbol
    def symbol(self, q):
        s, who, at = int(q['sym']), q.get('who', 'All'), int(q.get('at', 0))
        if q.get('copy'):                                    # asked for by one of its copies, as the shapes of the wheel are
            s = (self.row(s) or dict(sym=s))['sym']
        E = self.own()
        if not self.owns(s):
            raise ValueError
        E = [e for e in E if e[0] == s]
        R = self.ask('select r.id, r.who, r.reading from crib r join copy c on c.id=r.id where c.sym=?', (s,))
        read = collections.defaultdict(dict)
        for i, w, a in R:
            read[i][w] = a
        for _, i, _, a, how in E:
            if how == 'ink' and a:
                read[i]['You'] = a
        copies, aside = self.members(s)                       # aside: what this person took out of the symbol
        if self.M:                                            # as the corrections of master mode leave it
            for i in [z[0] for z in copies]:
                if i in self.M.rows or i in self.gone_by.get(self.who(), {}):
                    for w, a in self.ask('select who, reading from crib where id=?', (i,)):
                        read[i][w] = a
                    if self.M.rows.get(i, {}).get('reading'):
                        read[i]['Reference'] = self.M.rows[i]['reading']
            left = {z[0] for z in copies}
            for i in [i for i in read if i not in left and 'You' not in read[i]]:
                del read[i]
        count = lambda z: collections.Counter(z).most_common(8)
        out, came = {z[0] for z in aside}, self.gone_by.get(self.who(), {}) if self.M else {}
        for i in out:
            read.pop(i, None)
        E = [e for e in E if e[4] != 'ink' or e[1] not in out]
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
            L += [dict(id=i, line=l, k=k, w=w, d=d, photo=bool(p), out=True, to=self.A.view(self.A.rows[self.A.find(g)])[:2] if g is not None and self.A.find(g) is not None else None, read={}) for i, l, k, w, d, p, g in aside]
        else:
            c = [z for z in copies if who == 'All' or who in read.get(z[0], {})]
            c.sort(key=lambda z: (-len(read.get(z[0], {})), z[0]))
            L = [dict(id=i, line=l, k=k, w=w, d=d, photo=bool(p), came=i in came, read=read.get(i, {})) for i, l, k, w, d, p in c]
        n = self.A.at.get(s)
        return dict(symbol=self.A.view(self.A.rows[n]) if n is not None else None, stats=self.stats(s) if who == 'All' and not at else None, sources=src, shown_out=s in out, total=len(L), copies=L[at:at + 24], window=[LEFT, TOP, WIDE, HIGH])

    def vary(self):
        """how much the copies of a symbol differ from one another in shape: 0 when they are all the same, 1 when no two have ink in common. worked out once for a book and kept beside it"""
        f = self.db + '.vary.json'
        key = [os.path.getsize(self.db), int(os.path.getmtime(self.db))]
        try:
            z = json.load(open(f))
            if z['key'] == key:
                self.spread = {int(k): v for k, v in z['spread'].items()}
                return
        except (OSError, ValueError, KeyError):
            pass
        L, by = self.ask('select sym, d from copy where sym in (select sym from copy group by sym having count(*)>1) order by id'), collections.defaultdict(list)
        for s, d in L:
            by[s].append(d)
        o = {}
        for s, q in by.items():
            q = [q[k] for k in np.unique(np.linspace(0, len(q) - 1, min(60, len(q))).astype(int))]
            X = np.stack([self.near.picture(self.near.absolute(d))[0].reshape(-1) for d in q]).astype(np.float32)
            n, both, k = X.sum(1), X @ X.T, len(q)
            o[s] = round(1 - float(((both / np.maximum(n[:, None] + n - both, 1)).sum() - k) / (k * (k - 1))), 4)
        self.spread, self.sorted = o, None
        try:
            json.dump(dict(key=key, spread=o), open(f, 'w'))
        except OSError:
            pass

    def scales(self):
        if self.scale is None:
            try:
                self.scale = {q[0]: q[1:] for q in self.ask('select sym, confidence, cruciality, influence, others from stat')}
            except sqlite3.OperationalError:                  # a project made before there were measures
                self.scale = {}
        return self.scale

    def table(self, q, refs):
        with self.A.lock:                                     # no symbol joins while the columns are made
            return self.table_(q, refs)

    def table_(self, q, refs):
        """the symbols with their measures. q: kind (many, one or all), sort [measure, 1 or -1] or nothing for the nearest first, fil {measure: t or b and a percentage}, at"""
        A, v = self.A, self.scales()
        ids = [r[0] for r in A.rows]
        net = self.net.get(self.who(), {})
        V = dict(used=np.array([r[2] for r in A.rows], float))
        for s, n in net.items():
            if s in A.at:
                V['used'][A.at[s]] -= n
        for k, name in enumerate(('confidence', 'cruciality', 'influence')):
            V[name] = np.array([np.nan if i not in v or v[i][k] is None else v[i][k] for i in ids], float)
        w = self.spread or {}
        V['variance'] = np.array([w.get(i, np.nan) for i in ids], float)
        r = self.row(q['me']) if q.get('me') is not None else None
        if r:                                                 # like the ink of this shape itself
            a, c = self.near.picture(self.near.absolute(r['d']))
            refs = [dict(m=base64.b64encode(np.packbits(a.reshape(-1)).tobytes()).decode(), cy=c, w=1, v={})]
        near_ = A.score(refs)
        V['similarity'] = np.clip(near_, 0, 1).astype(float)
        on = np.ones(len(ids), bool)
        on[[n for n in {*range(A.first, len(ids)), *A.empty, *(A.at[s] for s in A.bare.get(self.who(), ()) if s in A.at)} if A.off(n)]] = False
        if q.get('kind') in ('many', 'one'):
            on &= (V['used'] > 1) == (q['kind'] == 'many')
        crowd, often = self.work()
        if crowd >= self.CROWD:                               # how often copies of a symbol were done, by all together
            V['completed'] = np.zeros(len(ids))
            for i, c in often.items():
                r = self.row(i)
                if r and r['sym'] in A.at:
                    V['completed'][A.at[r['sym']]] += c
        if q.get('done') in ('yes', 'no'):                    # what this person has worked on
            mine = {e[0] for e in self.own() if e[4] == 'ink'}
            on &= np.array([i in mine for i in ids]) == (q['done'] == 'yes')
        keep = on.copy()
        for name, f in (q.get('fil') or {}).items():
            if f:
                w = np.sort(V[name][on & ~np.isnan(V[name])])
                n = min(len(w), max(1, round(len(w) * min(100, max(1, int(f[1:]))) / 100)))
                keep &= (V[name] >= w[-n] if f[0] == 't' else V[name] <= w[n - 1]) if len(w) else False
        L = np.nonzero(keep)[0]
        if q.get('sort'):
            name, way = q['sort']
            x = V[name][L] * (1 if way > 0 else -1)
            L = L[np.argsort(np.where(np.isnan(x), np.inf, x), kind='stable')]
        else:
            L = L[np.argsort(-near_[L], kind='stable')]
        at = max(0, int(q.get('at', 0)))
        top = {k: float(np.nanmax(x[on])) if (on & ~np.isnan(x)).any() else 1. for k, x in V.items()}
        return dict(total=len(L), top=top, crowd=crowd >= self.CROWD, rows=[[A.view(A.rows[n]), {k: None if np.isnan(x[n]) else round(float(x[n]), 4) for k, x in V.items()}] for n in map(int, L[at:at + 40])])

    crowd = staticmethod(lambda: (0, 1, {}))                 # which of how many people is asking, and how many others have answered each shape

    work = staticmethod(lambda: (1, {}))                     # how many people have answered anything, and how often each shape was answered
    CROWD = 3                                                # from so many people on, completeness is shown as a measure of its own

    def order(self, ids):
        """the order in which the shapes come to a person: a random mixture of their own. about three of every five are drawn from those with much influence, cruciality and variance,
        the more the likelier. the others are drawn so that every profile, much, middling or little of each of the three, comes up again and again: a reader trained only on the hardest
        shapes would be a one-sided one. shapes that others have not answered yet are likelier, and everybody leans towards another part of the pack. so the work spreads evenly, with some repeats"""
        ids = list(dict.fromkeys(int(i) for i in ids))[:20000]
        v, w = self.scales(), self.spread or {}
        sym = [(self.row(i) or dict(sym=None))['sym'] for i in ids]
        R = []
        for k in range(3):                                    # each measure as a place from 0 to 1 among these shapes; unknown counts as the middle
            x = np.array([(v[s][2 - k] if k < 2 else w.get(s)) if s in v or k == 2 else None for s in sym], object)
            x = np.array([np.nan if z is None else float(z) for z in x])
            p, ok = np.full(len(x), .5), ~np.isnan(x)
            if ok.sum() > 1:
                q = np.sort(x[ok])
                p[ok] = (np.searchsorted(q, x[ok], 'left') + np.searchsorted(q, x[ok], 'right')) / 2 / len(q)
            R.append(p)
        P = np.stack(R, 1).reshape(len(ids), 3)
        cell = [tuple(int(z) for z in np.minimum(2, p * 3)) for p in P]
        me, many, done = self.crowd()
        draw = np.random.default_rng(int(hashlib.sha256(('mix' + self.who()).encode()).hexdigest()[:12], 16))
        part = np.random.default_rng(203).permutation(len(ids)) % many == me % many       # my part of the pack
        lean = np.log(np.where(part, 3., 1.)) - 1.2 * np.log1p([done.get(i, 0) for i in ids])
        luck = lambda: draw.gumbel(size=len(ids))             # drawing by weight without putting back
        lead = [int(n) for n in np.argsort(9 * P.mean(1) + lean + luck())]
        lots, had, used, out = collections.defaultdict(list), collections.Counter(), set(), []
        for n in np.argsort(lean + luck()):
            lots[cell[n]].append(int(n))
        while len(out) < len(ids):
            if draw.random() < .6:
                n = lead.pop()
            else:                                             # one of the profiles that had few turns so far
                L = [c for c in sorted(lots) if lots[c]]
                w = np.array([1 / (1 + had[c]) ** 2 for c in L])
                n = lots[L[draw.choice(len(L), p=w / w.sum())]].pop() if L else lead.pop()
            if n not in used:
                used.add(n)
                out.append(n)
                had[cell[n]] += 1
        return [ids[n] for n in out]

    def film(self, k):
        """real cases of this book that show what a measure is: symbols with much and with little of it, their copies, and a piece of a real page"""
        if k not in ('confidence', 'variance', 'used', 'pages', 'cruciality', 'influence'):
            raise ValueError
        if not hasattr(self, 'films'):
            self.films = {}
        if k in self.films:
            return self.films[k]
        A, v, w = self.A, self.scales(), self.spread or {}
        n_ = dict(self.ask('select sym, count(*) from copy group by sym'))
        class Z: pass
        L = []
        for r in A.rows[:A.first]:
            if r[2] and n_.get(r[0]) and r[0] in v:
                q = np.concatenate([np.array(p) for p in self.near.absolute(r[5])])
                z = Z()
                z.s, z.n, z.row = r[0], n_[r[0]], [*r[:2], n_[r[0]], *r[3:]]
                z.conf, z.cru, z.inf, z.oth = v[r[0]][0], v[r[0]][1], v[r[0]][2], json.loads(v[r[0]][3] or '[]')
                z.big = 26 <= np.ptp(q[:, 0]) <= 95 and 28 <= np.ptp(q[:, 1]) <= 110
                z.var = w.get(r[0])
                L.append(z)
        B = [z for z in L if z.big] or L
        often = lambda m, X=B: [z for z in X if z.n >= m] or [z for z in X if z.n >= 5] or X
        doubt = None
        f = os.path.join(os.path.dirname(os.path.abspath(self.db)), 'doubt.npy')
        if os.path.exists(f):
            doubt = np.load(f)
        def case(z, m=14, by=None):
            C = self.ask('select id, line, side, w, d from copy where sym=? and x is not null order by id', (z.s,))
            u = {c[0]: float(doubt[c[0]]) for c in C if doubt is not None and c[0] < len(doubt) and doubt[c[0]] == doubt[c[0]]}
            if by == 'doubt' and u:
                C = sorted((c for c in C if c[0] in u), key=lambda c: -u[c[0]])[:m]
            else:
                C = [C[i] for i in np.unique(np.linspace(0, len(C) - 1, min(m, len(C))).astype(int))]
            return dict(row=z.row, confidence=z.conf, cruciality=z.cru, influence=z.inf, variance=z.var, others=z.oth[:3], pages=self.ask('select count(distinct side) from copy where sym=?', (z.s,))[0][0],
                        copies=[dict(id=i, line=l, side=s, w=wd, d=d, doubt=round(u[i], 3) if i in u else None) for i, l, s, wd, d in C])
        o = {}
        if k == 'confidence':
            o['high'] = case(max(often(12, [z for z in B if z.row[3]] or B), key=lambda z: (round(z.conf, 2), z.n)))
            o['low'] = case(min(often(5, [z for z in B if len(z.oth) > 1] or B), key=lambda z: z.conf))
        elif k == 'variance':
            X = [z for z in often(12) if z.var is not None]
            if X:
                o['low'] = case(min(X, key=lambda z: z.var), 12)
                o['high'] = case(max([z for z in X if z.conf >= .97 and z.row[3]] or X, key=lambda z: z.var), 12)
        elif k in ('used', 'pages'):
            o['high'] = case(max(B, key=lambda z: z.n), 40)
            o['low'] = case(max([z for z in B if z.n == 1] or [min(B, key=lambda z: z.n)], key=lambda z: z.conf))
        elif k == 'cruciality':
            t = max(B, key=lambda z: z.cru or 0)
            o['high'] = case(t, 9, 'doubt')
            o['low'] = case(min([z for z in B if z.n >= max(5, t.n / 12)], key=lambda z: (z.cru or 0) / z.n), 9)
        elif k == 'influence':
            X = [z for z in B if z.inf is not None]
            t = max(X, key=lambda z: z.inf) if X else max(B, key=lambda z: z.n)
            o['high'] = dict(case(t, 6), page=self.piece(t.s))
            if X:
                o['low'] = case(min(often(12, X), key=lambda z: z.inf), 6)
        if k != 'variance' or self.spread is not None:
            self.films[k] = o
        return o

    def piece(self, s):
        """a piece of a real page where a symbol stands thickly: the outlines of its ink, those of the symbol apart from the others"""
        side = self.ask('select side from copy where sym=? and x is not null group by side order by count(*) desc limit 1', (s,))[0][0]
        L = self.ask('select id, sym, x, base, pitch, w, d from copy where side=? and x is not null', (side,))
        p = float(np.median([z[4] for z in L]))
        H, W = 6 * p, 6 * p * 320 / 190
        M = [(z[2], z[3]) for z in L if z[1] == s]
        cx, cy = max(M, key=lambda c: sum(1 for m in M if abs(m[0] - c[0]) < W / 2 and abs(m[1] - c[1]) < H / 2))
        k, out = 190 / H, [[], []]
        for i, y, x, b, q, w, d in L:
            X, Y = (x - cx) * k + 160, (b - cy) * k + 95
            if -20 < X < 330 and -20 < Y < 210:
                f = q / 100 * k
                out[y == s].append(''.join('M' + 'L'.join(f'{a * f + X:.1f} {c * f + Y:.1f}' for a, c in P) + 'Z' for P in self.near.absolute(d) if len(P) > 2))
        return dict(side=side, rest=''.join(out[0]), mine=out[1])

    def stats(self, s):
        """the measures of one symbol, each with the share of like symbols that lie below it, and its neighbours in the text and in shape"""
        A, n = self.A, self.A.at.get(s)
        if n is None:
            return None
        self.scales()
        if self.sorted is None:                               # symbols that come back are compared with each other, those that stand once likewise
            self.sorted = {(m, k): np.sort([v[k] for i, v in self.scale.items() if v[k] is not None and i in A.at and (A.rows[A.at[i]][2] > 1) == m]) for m in (False, True) for k in range(3)}
        many, v, out = A.rows[n][2] > 1, self.scale.get(s), []
        for k, name in enumerate(('confidence', 'cruciality', 'influence')):
            if v and v[k] is not None:
                q = self.sorted[many, k]
                out.append(dict(name=name, value=v[k], above=round(100 * float(np.searchsorted(q, v[k])) / max(1, len(q))), average=round(float(np.mean(q)), 4)))
        own = s <= -TEAM or self.A.less(s) != 0 or any(z == s for z, _ in self.gone_by.get(self.who(), {}).values())
        here = ('id in (%s)' % ','.join(str(int(z[0])) for z in self.members(s)[0])) if own else 'sym=%d' % s      # its copies, as this person sees them
        if self.spread and self.spread.get(s) is not None:
            q = np.sort(list(self.spread.values()))
            out.insert(1, dict(name='variance', value=self.spread[s], above=round(100 * float(np.searchsorted(q, self.spread[s])) / len(q)), average=round(float(np.mean(q)), 4)))
        pages, lines = self.ask(f'select count(distinct side), count(distinct line) from copy where {here}')[0]
        many_, see = A.view(A.rows[n])[2], lambda i: A.view(A.rows[i])
        total = self.ask('select count(*) from copy')[0][0]
        rank = 1 + sum(1 for r in A.rows if r[2] > many_)
        big = lambda i: i in A.at and i != s and (lambda q: q[4] >= 12 or max(y for p in self.near.absolute(q[5]) for _, y in p) - min(y for p in self.near.absolute(q[5]) for _, y in p) >= 22)(A.rows[A.at[i]])
        beside = {}
        for name, d in (('before', -1), ('after', 1)):         # specks between the letters are passed over
            L = self.ask('select n.sym, count(*) from copy c join copy n on n.line=c.line and n.k=c.k+? where c.' + here + ' group by n.sym order by 2 desc limit 40', (d,))
            beside[name] = [[see(A.at[i]), c] for i, c in L if big(i)][:6]
        P = self.near.absolute(A.rows[n][5])
        like = A.like(P)[2]
        alike = [[see(k), round(100 * float(like[k]))] for k in map(int, np.argsort(-like, kind='stable')[:60]) if k != n and not A.off(k) and A.rows[k][2] > 1][:6]
        same = [r[2] for r in A.rows if (r[2] > 1) == many]
        return dict(measures=out, used_average=round(sum(same) / max(1, len(same)), 1), pages=pages, lines=lines, share=round(100 * many_ / max(1, total), 2), rank=rank, others=json.loads(v[3]) if v and v[3] else [], alike=alike, **beside)

    # ---- which copies stand together, as one person sees it. nothing here touches the reference: every step is kept as a vote of that person
    def stands(self, r):
        """the symbol in which a copy stands for this person; None when they took it out and put it nowhere"""
        z = self.gone_by.get(self.who(), {}).get(r['id']) if self.M else None
        return z[1] if z and z[0] == r['sym'] else r['sym']

    def owns(self, i):
        if i >= 0 or -TEAM < i <= -2_000_000_000:
            return True
        if i <= -TEAM:
            return i in self.teams and self.teams[i][0] == self.who()
        return self.answer is None or self.answer(-i // 100) is not None

    def tally(self):
        """how many copies more or fewer every symbol has for this person"""
        w, net = self.who(), collections.Counter()
        for i, (s, g) in self.gone_by.get(w, {}).items():
            if not self.M or i not in self.M.fix and i not in self.M.rows or i in self.M.rows and self.M.rows[i]['sym'] == s:
                net[s] += 1
                if g is not None:
                    net[g] -= 1
        self.net[w] = net
        self.A.bare[w] = {s for s, n in net.items() if n > 0 and s in self.A.at and self.A.rows[self.A.at[s]][2] <= n} | {g for g, z in self.teams.items() if z[0] == w and net[g] >= 0}

    def members(self, s):
        """the copies of a symbol for this person: [(number, line, place, width, outline, has a photograph)], and those they took out, each with where it went"""
        L = self.ask('select id, line, k, w, d, x is not null from copy where sym=?', (s,))
        if not self.M:
            return L, []
        v_ = lambda v: (v['id'], v['line'], v['k'], v['w'], v['d'], v['x'] is not None)
        L = [z for z in L if z[0] not in self.M.fix] + [v_(v) for v in self.M.rows.values() if v['sym'] == s]
        mine = self.gone_by.get(self.who(), {})
        took = {i: g for i, (z, g) in mine.items() if z == s}
        out = [(*z, took[z[0]]) for z in L if z[0] in took]
        L = [z for z in L if z[0] not in took]
        for i, (z, g) in mine.items():
            if g == s:
                r = self.row(i)
                if r and r['sym'] == z:
                    L.append(v_(r))
        return L, out

    def middle(self, R):
        """of some copies the one that is most like all the others"""
        R = [R[k] for k in np.unique(np.linspace(0, len(R) - 1, min(160, len(R))).astype(int))]
        X = np.stack([self.near.picture(self.near.absolute(r['d']))[0].reshape(-1) for r in R]).astype(np.float32)
        both, n = X @ X.T, X.sum(1)
        return R[int((both / np.maximum(n[:, None] + n - both, 1)).mean(1).argmax())]

    def apart(self, q):
        """somebody says that copies do not belong to a symbol, and perhaps where they do: in another symbol, or in a new group of their own. or takes that back.
        it counts for them alone; all votes are kept for the weighing"""
        w, s, out, goal = self.who(), int(q['sym']), bool(q['out']), q.get('goal')
        I = list(dict.fromkeys(int(i) for i in (q['ids'] if 'ids' in q else [q['id']])))
        if not self.M or not 0 < len(I) <= 500:
            raise ValueError
        self.own()
        with self.lock:
            if self.A.find(s) is None or not self.owns(s):
                raise ValueError
            R = [self.row(i) for i in I]
            for r in R:                                       # only what stands there can be taken out, only what was taken out can come back
                if not r or (self.stands(r) != s if out else r['sym'] != s or self.stands(r) == s):
                    raise ValueError
            new = out and goal == 'new'
            if not out:
                goal = None
            elif not new and goal is not None:
                goal = int(goal)
                n = self.A.find(goal)
                if n is None or goal == s or not self.owns(goal) or self.A.off(n) and any(r['sym'] != goal for r in R):
                    raise ValueError
            if new and sum(1 for z in self.teams.values() if z[0] == w) >= (300 if w else 2000):
                raise ValueError
            if out and w and len(self.gone_by.get(w, ())) + len(I) > 20_000:      # enough for one person
                raise ValueError
            at, c = time.strftime('%Y-%m-%dT%H:%M:%S%z'), self.M.open()
            try:
                with c:
                    if new:
                        m = self.middle(R)
                        k = 1 + max([z[1] for z in self.teams.values() if z[0] == w], default=0)
                        goal = -(TEAM + c.execute('insert into team(who, k, w, d, at) values(?,?,?,?,?)', (w, k, m['w'], m['d'], at)).lastrowid)
                    back = [not out or goal == r['sym'] for r in R]       # added to the symbol it came from: that is, put back
                    c.executemany('insert into apart(who, copy, sym, at, out, goal) values(?,?,?,?,?,?)', [(w, r['id'], r['sym'], at, int(not b), None if b else goal) for r, b in zip(R, back)])
            finally:
                c.close()
            if new:
                self.teams[goal] = (w, k, m['w'], m['d'])
            mine = self.gone_by.setdefault(w, {})
            for r, b in zip(R, back):
                mine.pop(r['id'], None) if b else mine.__setitem__(r['id'], (r['sym'], goal))
            self.seen.pop(w, None)
            self.own()
            v = lambda i: self.A.view(self.A.rows[self.A.find(i)])
            return dict(out=out, symbol=v(s), other=v(goal) if goal is not None else None)

    # ---- the families of the alphabet, as each person arranges them. every step is kept; the last can be taken back. it counts for them, and as a vote for all (export.py)
    def kin_load(self):
        c = self.M.open()
        try:
            c.execute('create table if not exists kin(n integer primary key autoincrement, who text, at text, did text, gone integer default 0)')
            c.commit()
            L = c.execute('select who, did from kin where gone=0 order by n').fetchall()
        finally:
            c.close()
        K = {}
        for w, d in L:
            moved, joined = K.setdefault(w, ({}, {}))
            d = json.loads(d)
            if d['do'] == 'move':
                moved.update({i: d['to'] for i in d['ids']})
                joined.pop(d['to'], None) if d.get('new') else None
            else:
                a = d['heads'][0]
                for b in d['heads'][1:]:
                    joined[b] = a
                joined.pop(a, None)
        with self.A.lock:
            self.A.kin = K
            self.A.kept.clear()

    def kin(self, q):
        w, A, do = self.who(), self.A, q['do']
        if not self.M or not A:
            raise ValueError
        self.own()
        mine = lambda i: A.find(int(i)) is not None and self.owns(int(i))
        moved, joined = A.kin.get(w, ({}, {}))
        head = lambda i: A.home(A.at[int(i)], moved, joined)
        face = lambda h: int(str(h).split(':')[0])
        known = lambda h: mine(face(h)) and (':' not in str(h) or h in set(moved.values())) and h not in joined      # a family that is there
        if do == 'all':                                       # every symbol of one family, to choose them all at once
            if not known(q['of']):
                raise ValueError
            return dict(ids=[A.rows[n][0] for n in range(len(A.rows)) if not A.off(n) and str(A.home(n, moved, joined)) == str(q['of'])][:5000])
        if do == 'near':                                      # the main symbols of the families, the one that is most like these symbols first
            I = [int(i) for i in q['ids'][:12]]
            if not I or not all(map(mine, I)):
                raise ValueError
            v = np.mean([A.like(self.near.absolute(A.rows[A.at[i]][5]))[2] for i in I], 0)
            here, seen, L, at = {head(i) for i in I}, set(), [], max(0, int(q.get('at', 0)))
            for n in map(int, np.argsort(-v, kind='stable')):
                if A.off(n):
                    continue
                h = A.home(n, moved, joined)
                if h in seen or h in here:
                    continue
                seen.add(h)
                L.append([h, A.view(A.face(h))])
                if len(L) >= at + 30:
                    break
            return dict(heads=L[at:])
        c = self.M.open()
        try:
            if do == 'undo':
                r = c.execute('select max(n) from kin where who=? and gone=0', (w,)).fetchone()[0]
                if not r:
                    raise ValueError
                with c:
                    c.execute('update kin set gone=1 where n=?', (r,))
            else:
                if c.execute('select count(*) from kin where who=?', (w,)).fetchone()[0] >= (5000 if w else 50_000):
                    raise ValueError
                if do == 'move':
                    I = list(dict.fromkeys(int(i) for i in q['ids']))
                    new = q['to'] == 'new'
                    if not 0 < len(I) <= 5000 or not all(map(mine, I)) or not new and not known(q['to']):
                        raise ValueError
                    to = I[0] if new else q['to']
                    if new and len(I) > 2:                    # the one that is most like all others gives its face to the group
                        X = np.stack([np.unpackbits(A.P[A.at[i]]) for i in I[:160]]).astype(np.float32)
                        b, n = X @ X.T, X.sum(1)
                        to = I[int((b / np.maximum(n[:, None] + n - b, 1)).mean(1).argmax())]
                    if new:
                        to = f'{to}:{os.urandom(4).hex()}'
                    d = dict(do='move', ids=I, to=to, was=[head(i) for i in I], **(dict(new=1) if new else {}))
                elif do == 'merge':
                    H = list(dict.fromkeys(q['heads'][:50]))
                    if len(H) < 2 or not all(map(known, H)):
                        raise ValueError
                    d = dict(do='merge', heads=H)
                else:
                    raise ValueError
                with c:
                    c.execute('insert into kin(who, at, did) values(?,?,?)', (w, time.strftime('%Y-%m-%dT%H:%M:%S%z'), json.dumps(d)))
        finally:
            c.close()
        self.kin_load()
        return dict(done=do, fam=d['to'] if do == 'move' else d['heads'][0], head=A.view(A.face(d['to'] if do == 'move' else d['heads'][0]))) if do != 'undo' else dict(done=do)

    def goals(self, q):
        """the symbols that some copies are most like, to choose where they belong"""
        self.own()
        s, at = int(q['sym']), max(0, int(q.get('at', 0)))
        R = [r for r in (self.row(int(i)) for i in q['like'][:12]) if r]
        v = np.mean([self.A.like(self.near.absolute(r['d']))[2] for r in R], 0)
        L = []
        for n in map(int, np.argsort(-v, kind='stable')):
            if not self.A.off(n) and self.A.rows[n][0] != s:
                L.append(self.A.view(self.A.rows[n]))
                if len(L) >= at + 24:
                    break
        return dict(symbols=L[at:])

    def votes(self):
        """for the export: every copy that somebody took out of its symbol: {(copy, symbol, where to or None): [(who, when)]}"""
        c = self.M.open()
        L = c.execute('select who, copy, sym, at, goal from apart where n in (select max(n) from apart group by who, copy) and out=1').fetchall()
        c.close()
        by = collections.defaultdict(list)
        for w, i, s, at, g in L:
            by[i, s, g].append((w, at))
        return by

    def lens(self, s, full=False):
        """how a symbol looks when all its copies are laid on each other: where they stand on the line, their shape, their form in numbers, and its place among all symbols"""
        A, n, S = self.A, self.A.at.get(s), self.near.S
        if n is None or not self.owns(s):
            return None
        L = [(z[4], z[0], z[1], z[5]) for z in sorted(self.members(s)[0])] or [(A.rows[n][5], s, '', 0)]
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
                    varies=round(float(np.std(mid)), 1), map=dict(me=r2(me), dots=[r2(q) for q in Q], ids=[A.rows[k][0] for k in common], near=[[A.view(A.rows[common[k]]), r2(Q[k])] for k in [order[j] for j in (3, 8, 15, 25, 38, 55, 78, 105, 140, 185, 240, 310, 390, 480, 590, 720, 860, 1010, 1180, 1350) if j < len(order)]]))

    # ---- working on any copy
    def shape(self, i):
        """a copy as a shape to solve, with the symbols that come nearest as ready shapes"""
        r = self.row(i)
        if not r or r['x'] is None:
            return None
        P = self.near.absolute(r['d'])
        A, c = self.near.picture(P)
        s = self.A.score([dict(m=base64.b64encode(np.packbits(A.reshape(-1)).tobytes()).decode(), cy=c, w=1, v={})])
        at = self.stands(r)
        n = self.A.at.get(r['sym'] if at is None else at)
        mid, p, rows = r['w'] / 2, [], []
        for k in np.argsort(-s, kind='stable')[:200]:
            z = self.A.rows[k]
            if self.A.off(k) or z[0] == i:
                continue
            q = np.concatenate([np.array(u) for u in self.near.absolute(z[5])])
            lo, hi = q.min(0), q.max(0)
            p += [z[0], int(round(100 * min(1, float(s[k])))), int(round(mid - (lo[0] + hi[0]) / 2)), int(round(c - (lo[1] + hi[1]) / 2))]
            rows.append(self.A.view(z))
            if len(rows) == 24:
                break
        return dict(shape=[r['id'], max(1, self.A.view(self.A.rows[n])[2]) if n is not None else 1, r['w'], r['d'], p, [-95, -120, r['w'] + 190, 215], [None, None, None], (self.A.rows[n][1] if n is not None else '') or ''],
                    symbols=rows, line=r['line'], place=r['k'], first=(self.first(i) or r)['d'], gone=bool(self.M and i in self.M.gone))

    def meta(self, i):
        r = self.row(i)
        return r and dict(leaf=r['side'], side=r['side'], page=r['side'], line=r['line'], place_in_line=r['k'], shapes_in_line=r['n'], line_pitch=r['pitch'], symbol=r['sym'],
                          box_on_scan=None if r['x'] is None else [round(r['x']), round(r['base'] - r['pitch']), round(r['x'] + r['w'] * r['pitch'] / 100), round(r['base'] + .7 * r['pitch'])])
