"""what happens on the page, as small as can be: visits with their length, and every tap, drag, scroll and change of page as a few bytes. no pictures, nothing that is typed, no address.
where a finger was and what lay under it can be worked out again from these numbers, the shape and the view.
python visits.py: the summary; python visits.py 12: everything of visit 12"""
import base64, collections, json, os, re, sqlite3, struct, threading, time, zlib
PART, NAMES, DAY, ALL = 60_000, 300, 2_000_000, 300_000_000    # bytes in one parcel, new names in it, bytes from one person in a day (before packing), bytes in all: then it stops
KINDS = {1: 'tap', 2: 'drag', 3: 'page', 4: 'shape', 5: 'scroll', 6: 'size', 7: 'key', 8: 'trouble', 9: 'view', 10: 'away', 11: 'back'}


class Trace:
    def __init__(self, folder):
        self.db, self.lock = os.path.join(folder, 'trace.sqlite'), threading.Lock()

    def open(self):
        c = sqlite3.connect(self.db, timeout=20)
        c.execute('create table if not exists visit(n integer primary key, key text, who text, start integer, last integer, active integer, screen text, device text, taps integer, drags integer, bytes integer)')
        c.execute('create unique index if not exists visit_key on visit(who, key)')
        c.execute('create table if not exists part(visit integer, k integer, data blob, primary key(visit, k)) without rowid')
        return c

    def add(self, who, d):
        raw = base64.b64decode(str(d.get('b') or ''), validate=True)
        names = [re.sub(r'\s+', ' ', str(s))[:60] for s in list(d.get('names') or [])[:NAMES]]
        key, k, active = str(d['v'])[:24], int(d['k']), max(0, min(86400, int(d.get('active') or 0)))
        if len(raw) > PART or not 0 <= k < 100_000 or not re.fullmatch(r'[\w-]{6,24}', key):
            raise ValueError
        taps, drags = collections.Counter(e[1] for e in read(raw))['tap'], collections.Counter(e[1] for e in read(raw))['drag']      # raises when it is no proper stream
        u, now = str(d.get('ua') or ''), int(time.time())
        device = next((n for q, n in (('iPhone', 'iPhone'), ('iPad', 'iPad'), ('Android', 'Android'), ('Windows', 'Windows'), ('Mac', 'Mac'), ('Linux', 'Linux')) if q in u), 'other') + ' ' + next((n for q, n in (('Edg', 'Edge'), ('Firefox', 'Firefox'), ('CriOS', 'Chrome'), ('Chrome', 'Chrome'), ('Safari', 'Safari')) if q in u), '')
        version = re.search(r'(?:Edg|Firefox|CriOS|Chrome|Version)/(\d+)', u)
        device = (device + ' ' + (version[1] if version else '') + ' ' + re.sub(r'[^\w ,+:-]', '', str(d.get('more') or ''))[:60]).strip()
        data = zlib.compress(struct.pack('<I', len(raw)) + raw + json.dumps(names, ensure_ascii=False).encode(), 9)
        with self.lock:
            c = self.open()
            try:
                with c:
                    if (os.path.getsize(self.db) if os.path.exists(self.db) else 0) > ALL or (c.execute('select sum(bytes) from visit where who=? and last>?', (who, now - 86400)).fetchone()[0] or 0) > DAY:
                        return False
                    c.execute('insert or ignore into visit values(null,?,?,?,?,0,?,?,0,0,0)', (key, who, now, now, re.sub(r'[^\dx@./]', '', str(d.get('screen') or ''))[:40], device))
                    n = c.execute('select n from visit where who=? and key=?', (who, key)).fetchone()[0]
                    if c.execute('insert or ignore into part values(?,?,?)', (n, k, data)).rowcount:
                        c.execute('update visit set last=?, active=max(active, ?), taps=taps+?, drags=drags+?, bytes=bytes+? where n=?', (now, active, taps, drags, len(raw), n))
            finally:
                c.close()
        return True


def read(raw):
    """[(time in seconds, kind, numbers)] of one parcel; names are given by their number"""
    i, t, out = 0, 0, []

    def num():
        nonlocal i
        v = s = 0
        while True:
            b = raw[i]
            i += 1
            v |= (b & 127) << s
            s += 7
            if b < 128:
                return v >> 1 if not v & 1 else -((v + 1) >> 1)
            if s > 70:
                raise ValueError
    try:
        while i < len(raw):
            kind = raw[i]
            i += 1
            t += num()
            if kind == 1 or kind == 9:
                v = [num() for _ in range(3 if kind == 1 else 4)]
            elif kind == 2:
                v = [num(), num(), num(), num()]              # name, how long, where it begins; then the steps
                for _ in range(num()):
                    v += [num(), num()]
            elif kind in (5, 6):
                v = [num(), num()]
            elif kind in (3, 4, 7, 8):
                v = [num()]
            elif kind in (10, 11):
                v = []
            else:
                raise ValueError
            out.append((t / 100, KINDS[kind], v))
    except IndexError:
        raise ValueError
    return out


def visit(db, n):
    """a whole visit in words: [(time, kind, name or None, numbers)]"""
    c, names, out, base = sqlite3.connect(db), [], [], 0.
    for data, in c.execute('select data from part where visit=? order by k', (n,)):
        z = zlib.decompress(data)
        m = struct.unpack('<I', z[:4])[0]
        names += json.loads(z[4 + m:])
        L, start = read(z[4:4 + m]), base
        for t, kind, v in L:
            t = start + t
            base = t                                          # the clock runs on from parcel to parcel
            named = kind in ('tap', 'drag', 'page', 'scroll', 'key', 'trouble')
            out.append((t, kind, names[v[0]] if named and 0 <= v[0] < len(names) else None, v[1:] if named else v))
    c.close()
    return out


def layouts(db):
    """which layout people choose on a wide screen and which they stay with: {person: {layout: seconds at work}}, the last layout of each, and how often each was picked by hand.
    a pause of more than half a minute does not count as work"""
    c = sqlite3.connect(db)
    V = c.execute('select n, who from visit order by n').fetchall()
    c.close()
    T, last, picked = collections.defaultdict(collections.Counter), {}, collections.Counter()
    for n, who in V:
        now, before = None, None
        for t, kind, name, _ in visit(db, n):
            if now and before is not None:
                T[who][now] += min(30., max(0., t - before))
            before = t
            if kind == 'page' and (name or '').startswith('layout '):
                new = name[7:].split()[0]                    # what follows is how large they made the sections
                if now and now != new and 'phone' not in (now, new):
                    picked[new] += 1
                now = new
        if now and now != 'phone':
            last[who] = now
    return {w: {k: round(v) for k, v in x.items()} for w, x in T.items()}, last, picked


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf8')
    a = sys.argv[1:]
    n = int(a.pop(0)) if a and a[0].isdigit() else None
    db = os.path.join(a[0] if a else os.path.dirname(os.path.abspath(__file__)), 'trace.sqlite')
    if not os.path.exists(db):
        sys.exit('Nothing has been recorded yet.')
    if n is not None:
        for t, kind, name, v in visit(db, n):
            print(f'{t:9.2f}s  {kind:<8}{name or "":<44}{" ".join(map(str, v))[:160]}')
        sys.exit()
    c = sqlite3.connect(db)
    V = c.execute('select n, who, start, last, active, taps, drags, device, screen, bytes from visit order by n').fetchall()
    packed = c.execute('select coalesce(sum(length(data)),0) from part').fetchone()[0]
    m = lambda s: f'{s // 60}:{s % 60:02d}'
    print(f'{len(V)} visits by {len({v[1] for v in V})} people, {m(sum(v[4] for v in V))} minutes at work, {packed / 1000:.1f} KB in all, {packed / max(1, sum(v[4] for v in V)) * 3.6:.1f} KB for an hour\n')
    use = collections.Counter(name for v in V for _, kind, name, _ in visit(db, v[0]) if kind == 'tap')
    print('tapped most:', ', '.join(f'{k} {x}' for k, x in use.most_common(12)), '\n')
    T, last, picked = layouts(db)
    if last:                                                  # one person, one vote: what somebody uses most by the time spent, not who is here longest
        most = collections.Counter(max((k for k in x if k != 'phone'), key=lambda k: x[k]) for x in T.values() if any(k != 'phone' for k in x))
        print('layout on a computer, by people:', ', '.join(f'{k} {n}' for k, n in most.most_common()), '| used last:', ', '.join(f'{k} {n}' for k, n in collections.Counter(last.values()).most_common()), '| changed to by hand:', ', '.join(f'{k} {n}x' for k, n in picked.most_common()) or 'never')
        print('minutes at work:', ', '.join(f'{k} {sum(x.get(k, 0) for x in T.values()) / 60:.0f}' for k in sorted({k for x in T.values() for k in x})), '\nenough to choose the default from: ' + ('yes' if len(last) >= 10 else f'not yet, {len(last)} of 10 people'), '\n')
    for v in V[-40:]:
        print(f'{v[0]:4d}  {time.strftime("%Y-%m-%d %H:%M", time.localtime(v[2]))}  {(v[1] or "owner")[:9]:<9}  open {m(v[3] - v[2]):>6}  at work {m(v[4]):>6}  {v[5]:4d} taps {v[6]:4d} drags  {v[7]} {v[8]}')
