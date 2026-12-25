"""master mode: corrections of the reference itself, the outlines that the computer took from the page, not an answer of one player.
a correction is a list of steps: rub out what is no writing, give a part to the line above or below, add ink that was missed, put back what was there.
everything is kept: a correction never touches the first outline, a later one takes the place of an earlier one, and an empty one brings the first outline back"""
import json, sqlite3, threading, time
import numpy as np
from PIL import Image, ImageDraw
S = 3                                                           # dots for one unit
PAD, UP, DOWN = 110, 230, 215                                   # the window: room at the sides, above and below, 100 to a line pitch
NONE, HERE, ABOVE, BELOW = 0, 1, 2, 3
TO = dict(none=NONE, above=ABOVE, below=BELOW)
NEW = 2_000_000_000                                             # numbers of pieces that a correction gives to another line start here


def check(steps, w):
    """only well formed steps go in"""
    if not isinstance(steps, list) or len(steps) > 400:
        raise ValueError
    out = []
    for q in steps:
        if q['to'] not in ('none', 'above', 'below', 'back', 'add'):
            raise ValueError
        if q.get('all'):
            if q['to'] == 'add':
                raise ValueError
            out.append(dict(to=q['to'], all=True))
            continue
        p = [[round(float(x), 1), round(float(y), 1)] for x, y in q['p']]
        if not p or len(p) > 6000 or not 0 < float(q['w']) <= 120 or any(not (-PAD - 200 < x < w + PAD + 200 and -UP - 200 < y < DOWN + 200) for x, y in p):
            raise ValueError
        out.append(dict(to=q['to'], w=round(float(q['w']), 1), p=p))
    return out


def answers(a):
    """what the person said when the correction was checked with them: only known words and small numbers go in"""
    if not isinstance(a, dict):
        return None
    o = dict(sure=[q for q in ('rubbed', 'drawn', 'above', 'below') if q in (a.get('sure') or [])])
    for k in ('words', 'guess'):
        if a.get(k) in ('one', 'part', 'two', 'unsure'):
            o[k] = a[k]
    for k in ('gap', 'gap_odds', 'space_before', 'space_after'):
        if isinstance(a.get(k), (int, float)) and -1000 < a[k] < 1000:
            o[k] = round(float(a[k]), 3)
    if a.get('against_our_guess') is True:
        o['against_our_guess'] = True
    return o


def masks(P, w, steps):
    """who each dot of ink belongs to after the steps: a picture of NONE, HERE, ABOVE, BELOW"""
    W, H = int((w + 2 * PAD) * S), (UP + DOWN) * S
    first = np.zeros((H, W), bool)
    at = lambda x, y: ((x + PAD) * S, (y + UP) * S)
    for q in P:
        if len(q) > 2:
            im = Image.new('1', (W, H))
            ImageDraw.Draw(im).polygon([at(x, y) for x, y in q], fill=1)
            first ^= np.asarray(im)
    ink, own = first.copy(), np.where(first, HERE, NONE).astype(np.uint8)
    for q in steps:
        if q.get('all'):
            m = np.ones((H, W), bool)
        else:
            im = Image.new('1', (W, H))
            d, r, z = ImageDraw.Draw(im), q['w'] * S / 2, [at(x, y) for x, y in q['p']]
            if len(z) > 1:
                d.line(z, fill=1, width=max(1, round(2 * r)), joint='curve')
            for x, y in z:
                d.ellipse((x - r, y - r, x + r, y + r), fill=1)
            m = np.asarray(im)
        if q.get('area') is not None:                        # what the marker found: only the dark ink under it
            m = np.zeros((H, W), bool)
            for z in q['area']:
                im = Image.new('1', (W, H))
                ImageDraw.Draw(im).polygon([at(x, y) for x, y in z], fill=1)
                m ^= np.asarray(im)
        if q['to'] == 'back':
            own[m] = np.where(first[m], HERE, NONE)
            ink[m] = first[m]
        elif q['to'] == 'add':
            own[m] = HERE
            ink |= m
        else:
            own[m & ink] = TO[q['to']]
    return own


def dark(a):
    """the ink on a photograph: darker than halfway between the paper and the pen (Otsu)"""
    a = np.asarray(a, np.uint8)
    n = np.bincount(a.ravel(), minlength=256).astype(float)
    w, s = np.cumsum(n), np.cumsum(n * np.arange(256))
    v = (s[-1] * w / w[-1] - s) ** 2 / np.maximum(w * (w[-1] - w), 1)
    return a <= int(v.argmax())


class Master:
    def __init__(self, db, copies, borders):
        self.db, self.C, self.borders, self.lock = db, copies, borders, threading.RLock()
        self.done, self.fix, self.rows, self.gone, self.then = {}, {}, {}, set(), {}
        c = self.open()
        c.execute('create table if not exists fix(n integer primary key autoincrement, id integer, at text, steps text, reading text)')
        if 'said' not in [q[1] for q in c.execute('pragma table_info(fix)')]:
            c.execute('alter table fix add column said text')     # the answers to the questions before it was saved
        c.execute('create table if not exists drawn(id integer primary key, outline text, letter text)')      # symbols that drawings opened, as they were then
        c.commit()
        c.close()
        self.load()

    def open(self):
        return sqlite3.connect(self.db, timeout=20)

    def load(self):
        """what follows from all corrections in force"""
        c = self.open()
        F = c.execute('select n, id, at, steps, reading, said from fix where n in (select max(n) from fix group by id) order by n').fetchall()
        c.close()
        with self.lock:
            fix, rows, gone, now = {}, {}, set(), {n for n, *_ in F}
            if self.C.A:                                     # what an earlier correction opened is no longer there to be found
                self.C.A.empty |= {k for k in range(self.C.A.first, len(self.C.A.rows)) if self.C.A.rows[k][1] == 'corrected' and (-self.C.A.rows[k][0] - NEW) // 10 not in now}
            for n, i, at, steps, reading, said in F:
                steps = json.loads(steps)
                if steps or reading:
                    fix[i] = dict(n=n, at=at, steps=steps, reading=reading, said=json.loads(said) if said else None)
                    if n not in self.done:                    # a correction never changes once it is written
                        self.done[n] = self.work(n, i, steps, reading)
                    rows.update(self.done[n][0])
                    if self.done[n][1]:
                        gone.add(i)
            self.fix, self.rows, self.gone = fix, rows, gone  # all at once: nobody sees half of it
            self.count()

    def polygons(self, m):
        return [[(x / S - PAD, y / S - UP) for x, y in q] for q in self.borders(m)]

    def work(self, n, i, steps, reading):
        """the rows that one correction leaves, and whether nothing stays on this line"""
        r, rows = self.C.first(i), {}
        if not r:
            return rows, False
        if not steps:
            return {i: dict(r, reading=reading)}, False
        own = masks(self.C.near.absolute(r['d']), r['w'], steps)
        P = self.polygons(own == HERE)
        gone = not P
        if P:
            rows[i] = dict(r, d=self.C.write(P), sym=self.name(n, 0, P, r), reading=reading)
        L = self.C.lines(r)
        for part, side in ((ABOVE, 'above'), (BELOW, 'below')):
            P = self.polygons(own == part)
            if P:
                l, dy = L[side]
                P = [[(x, y - dy) for x, y in q] for q in P]
                j = NEW + i * 10 + part                       # the same number whenever this piece is corrected again
                rows[j] = dict(r, id=j, line=l or f"{r['line']} ({side})", k=0, base=None if r['base'] is None else r['base'] + dy * r['pitch'] / 100, d=self.C.write(P), sym=self.name(n, part, P, None), reading='', moved_from=i)
        return rows, gone

    def name(self, n, part, P, r):
        """the symbol of a corrected piece: the one it is near enough to, or a new one"""
        A = self.C.A
        if not A:
            return r['sym'] if r else None
        s, v = A.nearest(P)
        if v >= self.C.cut:
            return s
        j = -(NEW + n * 10 + part)
        x0 = min(x for q in P for x, _ in q)
        Q = [[(x - x0, y) for x, y in q] for q in P]
        return A.add([j, 'corrected', 0, '', round(max(x for q in Q for x, _ in q)), self.C.write(Q)], Q)

    def keep(self, j, P, letter):
        with self.lock:
            c = self.open()
            with c:
                c.execute('insert or ignore into drawn values(?,?,?)', (j, json.dumps([[[round(x, 1), round(y, 1)] for x, y in q] for q in P]), letter))
            c.close()

    def kept(self, j):
        c = self.open()
        z = c.execute('select outline, letter from drawn where id=?', (j,)).fetchone()
        c.close()
        return z and (json.loads(z[0]), z[1])

    def was(self, j):
        """the outline of a symbol that a correction opened, also when a later one has taken its place"""
        n, part = divmod(-int(j) - NEW, 10)
        c = self.open()
        z = c.execute('select id, steps from fix where n=?', (n,)).fetchone()
        c.close()
        r = z and self.C.first(z[0])
        if not r:
            return None
        P = self.polygons(masks(self.C.near.absolute(r['d']), r['w'], json.loads(z[1])) == (part or HERE))
        if not P:
            return None
        dy = 0 if not part else self.C.lines(r)['above' if part == ABOVE else 'below'][1]
        x0 = min(x for q in P for x, _ in q)
        return [[(x - x0, y - dy) for x, y in q] for q in P], ''

    def count(self):
        """copies of each symbol, as they are after the corrections"""
        A = self.C.A
        if not A:
            return
        d = {}
        for i in set(self.fix):
            r = self.C.first(i)
            if r:
                d[r['sym']] = d.get(r['sym'], 0) - 1
        for r in self.rows.values():
            d[r['sym']] = d.get(r['sym'], 0) + 1
        A.recount(d)

    def save(self, i, steps, reading, said=None):
        r = self.C.first(i)
        if not r:
            raise ValueError
        steps, reading = self.found(r, check(steps, r['w'])), str(reading or '').strip()[:60]
        said = answers(said)
        with self.lock:
            c = self.open()
            with c:
                c.execute('insert into fix(id, at, steps, reading, said) values(?,?,?,?,?)', (i, time.strftime('%Y-%m-%dT%H:%M:%S%z'), json.dumps(steps), reading, json.dumps(said) if said else None))
            c.close()
            self.load()
        return self.of(i)

    def found(self, r, steps):
        """the marker adds ink, not paper: of what it covers only the dark places count, and what the first outline had. where there is
        hardly anything dark, the ink has faded and the marker itself is taken"""
        if not any(q['to'] == 'add' for q in steps):
            return steps
        W, H = int((r['w'] + 2 * PAD) * S), (UP + DOWN) * S
        ink = None
        im = self.C.look(r, (-PAD, -UP, r['w'] + 2 * PAD, UP + DOWN), S) if r['x'] is not None else None
        if im is not None:
            ink = dark(im.convert('L').resize((W, H)))
        first = masks(self.C.near.absolute(r['d']), r['w'], []) == HERE
        for q in steps:
            if q['to'] == 'add':
                m = masks([], r['w'], [q]) == HERE
                k = m & (ink | first) if ink is not None else m
                q['area'] = [[[round(x, 1), round(y, 1)] for x, y in z] for z in self.polygons(k if k.sum() >= .06 * m.sum() else m)]
        return steps

    def of(self, i):
        """how one piece stands now"""
        f, r = self.fix.get(i), self.rows.get(i)
        return dict(id=i, fixed=bool(f), gone=i in self.gone, d=r['d'] if r else None, steps=f['steps'] if f else [], reading=f['reading'] if f else '')

    def all(self):
        return [{k: v for k, v in self.of(i).items() if k != 'steps'} for i in self.fix]

    def commits(self, n=200):
        """every correction, also those that a later one has taken the place of, newest first, each with the outline it left on its line"""
        c = self.open()
        F = c.execute('select n, id, at, steps, reading from fix order by n desc limit ?', (n,)).fetchall()
        c.close()
        o = []
        for n, i, at, steps, reading in F:
            r = self.C.first(i)
            if not r:
                continue
            if n not in self.then:
                P = self.C.near.absolute(r['d'])
                self.then[n] = self.C.write(self.polygons(masks(P, r['w'], json.loads(steps)) == HERE) if steps != '[]' else P), self.C.write(P)
            o.append(dict(id=i, at=at, reading=reading, d=self.then[n][0], first=self.then[n][1], w=r['w'], back=steps == '[]' and not reading, master=True))
        return o

    def export(self):
        """every correction in force, for the next run of the outlines"""
        for i, f in self.fix.items():
            r, o = self.C.first(i), self.rows.get(i)
            if r:
                yield dict(id=i, page=r['side'], line=r['line'], place_in_line=r['k'], date=f['at'], reading=f['reading'], checked=f['said'], not_writing=i in self.gone and not any(v.get('moved_from') == i for v in self.rows.values()), x=r['x'], base=r['base'], line_pitch=r['pitch'], first_outline=r['d'], outline=o['d'] if o else '',
                           to_other_lines=[dict(id=v['id'], line=v['line'], x=v['x'], base=v['base'], outline=v['d']) for v in self.rows.values() if v.get('moved_from') == i], steps=f['steps'])
