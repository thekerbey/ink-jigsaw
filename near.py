"""the alphabet of symbols that a book itself gives, those that stand only once as well, and which of them are nearest to a mark on the page.
nearness is made of overlap, form (spread, slant, skewness, kurtosis, size, place on the line) and how often two letters are taken for each other in this book.
symbols that look alike stand in one family, whatever letters they may be"""
import base64, collections, gzip, hashlib, json, os, re, threading
import numpy as np
from PIL import Image, ImageDraw
S, N, ALIKE = .55, 64, .5
MIX = .45, .35, .2
BITS = np.array([bin(i).count('1') for i in range(256)], np.uint8)
count = (lambda a: np.bitwise_count(a)) if hasattr(np, 'bitwise_count') else (lambda a: BITS[a])


def outline(d):
    return [[tuple(map(float, q.split())) for q in p.split('L')] for p in d.replace('Z', '').split('M') if p.strip()]


def absolute(d):
    """outlines may be written in steps (m, l, h, v) or in full; gives the polygons"""
    if re.fullmatch(r'[MLZ\d\s.,-]*', d):
        return outline(d.replace(',', ' '))
    out, x, y = [], 0., 0.
    for c, q in re.findall(r'([a-zA-Z])([^a-zA-Z]*)', d):
        v = [float(z) for z in re.findall(r'-?(?:\d+\.?\d*|\.\d+)', q)]
        if c in 'zZ':
            x, y = out[-1][0]
            continue
        for k in range(0, len(v), 1 if c in 'hHvV' else 2):
            a = v[k:k + 2]
            if c in 'hH':
                x = a[0] + (x if c == 'h' else 0)
            elif c in 'vV':
                y = a[0] + (y if c == 'v' else 0)
            else:
                x, y = (x + a[0], y + a[1]) if c.islower() else a
            if c in 'mM' and k == 0:
                out.append([])
            out[-1].append((x, y))
    return out


def picture(P):
    """the ink of a shape, middle on middle, and the height of its middle on the line"""
    q = np.concatenate([np.array(p) for p in P])
    c = (q.min(0) + q.max(0)) / 2
    a = np.zeros((N, N), bool)
    for p in P:
        if len(p) > 2:
            im = Image.new('1', (N, N))
            ImageDraw.Draw(im).polygon([((x - c[0]) * S + N / 2 - .5, (y - c[1]) * S + N / 2 - .5) for x, y in p], fill=1)
            a ^= np.asarray(im)
    return a, c[1]


def form(A, cy):
    """the form of masks in numbers: spread, slant, skewness and kurtosis across and down, size, fullness, and where they stand between the lines"""
    A = np.asarray(A, np.float32).reshape(-1, N, N)
    n = np.maximum(A.sum((1, 2)), 1)
    t = np.arange(N, dtype=np.float32)
    X, Y = A.sum(1), A.sum(2)
    dx, dy = t - (X @ t / n)[:, None], t - (Y @ t / n)[:, None]
    m = lambda q, d, k: (q * d ** k).sum(1) / n
    a, b = np.maximum(m(X, dx, 2), .1), np.maximum(m(Y, dy, 2), .1)
    xy = np.einsum('nyx,ny,nx->n', A, dy, dx) / n
    w, h = [np.where(q.any(1), N - 1 - (q[:, ::-1] > 0).argmax(1) - (q > 0).argmax(1), 0) for q in (X, Y)]
    return np.stack([a ** .5, b ** .5, xy / (a * b) ** .5, m(X, dx, 3) / a ** 1.5, m(Y, dy, 3) / b ** 1.5, np.minimum(6, m(X, dx, 4) / a ** 2), np.minimum(6, m(Y, dy, 4) / b ** 2), w, h,
                     n / ((w + 1) * (h + 1)), np.asarray(cy, np.float32).reshape(-1) / 8], 1).astype(np.float32)


class Shapes(dict):
    """outlines by number: those given, and any other from the alphabet, written out in full"""
    def __init__(self, given, alphabet):
        super().__init__(given)
        self.a = alphabet

    def __missing__(self, i):
        n = self.a.find(i)
        if n is None:
            raise KeyError(i)
        self[i] = ''.join('M' + 'L'.join(f'{x:g} {y:g}' for x, y in p) + 'Z' for p in absolute(self.a.rows[n][5]))
        return self[i]


class Alphabet:
    def __init__(self, path, rows=None):
        """path: symbols.json.gz, rows of id, name, copies, letter or nothing, width, outline; the commonest first"""
        raw = open(path, 'rb').read() if rows is None else json.dumps(rows).encode()
        self.rows = json.loads(gzip.decompress(raw)) if rows is None else rows
        self.at, self.first, self.shown = {r[0]: n for n, r in enumerate(self.rows)}, len(self.rows), {}
        self.me, self.less, self.bare = (lambda: ''), (lambda i: 0), {}     # who is asking; how many copies fewer a symbol has for them; the symbols without any left, by person
        self.lock, self.kept = threading.RLock(), collections.OrderedDict()
        key, f = hashlib.sha256(raw + open(__file__, 'rb').read()).hexdigest()[:16], path + '.npz'
        if os.path.exists(f):
            z = np.load(f)
            if str(z['key']) == key:
                self.P, self.F, self.dev, self.who = z['P'], z['F'], z['dev'], z['who']
                self.sizes()
                return
        q = [picture(absolute(r[5])) for r in self.rows]
        A = np.stack([a for a, _ in q])
        self.P = np.packbits(A.reshape(len(A), -1), 1)
        self.F = np.concatenate([form(A[k:k + 2000], [c for _, c in q[k:k + 2000]]) for k in range(0, len(A), 2000)])
        self.dev = np.maximum(self.F.std(0), 1e-3)
        self.sizes()
        # families: the commonest symbol opens one, and every symbol too unlike all heads so far opens one more; each goes to the head it is most like
        best, self.who = np.full(len(A), -1., np.float32), np.zeros(len(A), int)
        for n in range(len(A)):
            if best[n] < ALIKE:
                v = .55 * self.over(self.P[n]) + .45 * self.akin(self.F[n])
                v[n] = 2
                u = v > best
                best[u], self.who[u] = v[u], n
        np.savez(f, key=key, P=self.P, F=self.F, dev=self.dev, who=self.who)

    def sizes(self):
        self.size = np.sum(count(self.P), 1, dtype=np.int32)
        self.let = np.array([r[3] or f'#{r[0]}' for r in self.rows], object)
        self.named = np.array([bool(r[3]) for r in self.rows])

    # symbols that come from the drawings of the player stand after those of the book; one whose drawing was changed is no longer shown
    def off(self, n):
        return n in self.empty or self.rows[n][0] in self.bare.get(self.me(), ()) or n >= self.first and self.rows[n][0] not in self.shown.get(self.me(), ()) and self.rows[n][1] != 'corrected'

    empty, base = set(), None

    def recount(self, change):
        """copies after the corrections of master mode: {symbol: more or fewer}. a symbol without any copy left is not shown"""
        with self.lock:
            for n, c in (self.base or {}).items():
                self.rows[n][2] = c
            self.base = {self.at[s]: self.rows[self.at[s]][2] for s in change if s in self.at}
            for n in self.base:
                self.rows[n][2] += change[self.rows[n][0]]
            self.empty = {n for n in range(self.first, len(self.rows)) if self.rows[n][1] == 'corrected' and self.rows[n][2] < 1} | {n for n in self.base if self.rows[n][2] < 1 and self.rows[n][1] != 'yours'}
            self.kept.clear()

    lost = None                                             # finds again a symbol that came from an earlier drawing

    def find(self, i):
        if i not in self.at and self.lost:
            self.lost(i)
        return self.at.get(i)

    def show(self, ids):
        with self.lock:
            self.shown[self.me()] = set(ids)
            self.kept.clear()

    def like(self, P):
        a, c = picture(P)
        p, f = np.packbits(a.reshape(-1)), form(a[None], [c])[0]
        with self.lock:                                     # a symbol may be joining just now
            return p, f, .55 * self.over(p) + .45 * self.akin(f)

    def nearest(self, P):
        with self.lock:
            return self.nearest_(P)

    def nearest_(self, P):
        v = self.like(P)[2]
        v[[n for n in {*range(self.first, len(v)), *self.empty, *(self.at[i] for i in self.bare.get(self.me(), ()) if i in self.at)} if self.off(n)]] = -1
        n = int(v.argmax())
        return self.rows[n][0], float(v[n])

    def add(self, row, P, seen=True):
        with self.lock:
            if row[0] in self.at:
                self.empty.discard(self.at[row[0]])
                return row[0]
            p, f, v = self.like(P)
            n, heads = len(self.rows), np.unique(self.who)
            h = int(heads[v[heads].argmax()])
            self.P, self.F, self.who = np.vstack([self.P, p]), np.vstack([self.F, f]), np.append(self.who, h if v[h] >= ALIKE else n)
            self.rows, self.at[row[0]] = self.rows + [row], n
            self.sizes()
            if seen:
                self.shown.setdefault(self.me(), set()).add(row[0])
            self.kept.clear()
            return row[0]

    def over(self, p):
        both = np.sum(count(self.P & p), 1, dtype=np.int32)
        return both / np.maximum(self.size + int(count(p).sum()) - both, 1)

    def akin(self, f):
        return np.exp(-np.minimum(9, ((self.F - f) / self.dev) ** 2).mean(1))

    def score(self, refs):
        with self.lock:
            return self.score_(refs)

    def score_(self, refs):
        out = np.zeros(len(self.rows), np.float32)
        for r in refs[:8]:
            p = np.frombuffer(base64.b64decode(r['m']), np.uint8)
            if len(p) != N * N // 8:
                raise ValueError
            shape = MIX[0] * self.over(p) + MIX[1] * self.akin(form(np.unpackbits(p).reshape(1, N, N), [float(r['cy'])])[0])
            v = r.get('v') or {}
            if any(k[:1] != '#' for k in v):                    # a symbol nobody has read yet is judged by its shape alone
                s = np.where(self.named, shape + MIX[2] * np.array([v.get(x, 0) for x in self.let], np.float32), shape / (MIX[0] + MIX[1]))
            else:
                s = shape / (MIX[0] + MIX[1])
            out = np.maximum(out, float(r.get('w', 1)) * s)
        return out

    def order(self, refs):
        """families, the nearest first, each with its symbols, the nearest first"""
        k = self.me() + hashlib.sha256(json.dumps(refs, sort_keys=True).encode()).hexdigest()
        with self.lock:
            if k in self.kept:
                return self.kept[k]
        with self.lock:
            s = self.score(refs)
            fam, (moved, joined) = collections.defaultdict(list), self.kin.get(self.me(), ({}, {}))
            for n in np.argsort(-s, kind='stable'):
                if self.off(int(n)):
                    continue
                fam[self.home(int(n), moved, joined)].append(int(n))
            o = sorted(fam.items(), key=lambda z: -float(s[z[1][:2]].mean()))
        with self.lock:
            self.kept[k] = o
            while len(self.kept) > 6:
                self.kept.popitem(last=False)
        return o

    kin = {}                                                # by person: (symbols they moved: {symbol: head of the family}, families they merged: {head: head})

    def home(self, n, moved, joined):
        """the family of a symbol as this person has it: the number of its main symbol, or 'number:mark' for a family that somebody opened"""
        h = moved.get(self.rows[n][0])
        h = self.rows[int(self.who[n])][0] if h is None else h
        for _ in range(60):
            if h not in joined:
                break
            h = joined[h]
        return h

    def face(self, h):
        """the main symbol of a family"""
        return self.rows[self.find(int(str(h).split(':')[0]))]

    def view(self, r):
        """a symbol as this person sees it"""
        n = self.less(r[0])
        return [*r[:2], max(0, r[2] - n), *r[3:]] if n else r

    owns = None                                             # may this person see this symbol? those that came from a drawing or a group of somebody are theirs alone

    def ask(self, q):
        """what the page asks for: symbols by number, more of one family, or the next families"""
        if 'ids' in q:
            return dict(symbols=[self.view(self.rows[n]) for n in (self.find(int(i)) for i in q['ids'][:500] if not self.owns or self.owns(int(i))) if n is not None])
        o = self.order(q['refs'])
        if 'of' in q:                                        # more of the family with this head
            L, a = next((L for h, L in o if str(h) == str(q['of'])), []), int(q['at'])
            return dict(symbols=[self.view(self.rows[n]) for n in L[a:a + 40]])
        if 'row' in q:
            L, a = o[int(q['row'])][1], int(q['at'])
            return dict(symbols=[self.view(self.rows[n]) for n in L[a:a + 40]])
        a = int(q.get('from', 0))
        return dict(rows=len(o), symbols=sum(len(L) for _, L in o), next=[dict(row=n, fam=h, head=self.view(self.face(h)), size=len(L), first=[self.view(self.rows[z]) for z in L[:12]]) for n, (h, L) in enumerate(o[a:a + 14], a)])
