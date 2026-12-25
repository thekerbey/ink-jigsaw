"""Serve a project on this computer and keep every answer in its answers.sqlite. Nothing is overwritten: each change is a new row.

  python server.py projects/mybook            then open http://localhost:8793
  python server.py projects/mybook --allow my-pc.tail1234.ts.net     also answer to that name, through a private link

It listens on this computer only and has no sign-in of its own. To use it from a phone, put a private link such as
"tailscale serve" in front of it. Do not open the port to the internet.
"""
import argparse, gzip, hashlib, http.server, json, os, re, sqlite3, threading, time, webbrowser

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('project')
ap.add_argument('--port', type=int, default=8793)
ap.add_argument('--allow', action='append', default=[], metavar='NAME', help='another host name to answer to')
ap.add_argument('--open', action='store_true', help='open the browser')
A = ap.parse_args()
P = os.path.abspath(A.project)
SHAPES = open(os.path.join(P, 'shapes.json.gz'), 'rb').read()
META = json.load(open(os.path.join(P, 'meta.json'), encoding='utf8'))
VER = hashlib.sha256(SHAPES).hexdigest()[:10]
PAGES = open(os.path.join(P, 'pages.txt'), encoding='utf8').read().strip() if os.path.exists(os.path.join(P, 'pages.txt')) else ''
DB, LOCK = os.path.join(P, 'answers.sqlite'), threading.Lock()
HOSTS = {f'localhost:{A.port}', f'127.0.0.1:{A.port}', *A.allow}


ONE = threading.RLock()


def alphabet(N={}):
    """every symbol of the book (near.py); read at the first use"""
    with ONE:
        if not N:
            from near import Alphabet
            f, rows = os.path.join(P, 'symbols.json.gz'), None
            if not os.path.exists(f):                            # a project made before: its loose shapes are all there is
                J = json.loads(gzip.decompress(SHAPES))
                rows = [[k, str(k), 0, l[0], l[1], l[2]] for k, l in zip(J['ids'], J['lib'])]
            N['a'] = Alphabet(f, rows)
        return N['a']


def book(N={}):
    """every copy of every symbol (copies.py), if this book has them"""
    with ONE:
        if 'a' not in N:
            f = os.path.join(P, 'copies.sqlite')
            if not os.path.exists(f):
                return None
            from copies import Copies
            import near, meant
            N['a'] = Copies(f, PAGES, near, meant, alphabet(), latest, answer, os.path.join(P, 'master.sqlite'))
        return N['a']


def traces(N={}):
    """what is done on the page, in numbers (visits.py)"""
    with ONE:
        if 'a' not in N:
            from visits import Trace
            N['a'] = Trace(P)
        return N['a']


def bugs(N={}):
    """the reports of mistakes (bugs.py)"""
    with ONE:
        if 'a' not in N:
            from bugs import Bugs
            N['a'] = Bugs(P, answers=True)
        return N['a']


def answer(n):
    c = db()
    r = c.execute('select id, answer from answers where n=?', (n,)).fetchone()
    c.close()
    return (r[0], json.loads(r[1])) if r else None


def latest():
    """the last answer to every shape: [(number, shape, answer)]"""
    c = db()
    r = c.execute('select n, id, answer from answers where n in (select max(n) from answers where (? or coalesce(json_extract(answer,\'$.practice\'),0)=0) group by id) order by n', (practice(),)).fetchall()
    c.close()
    return [(n, i, json.loads(a)) for n, i, a in r if a != 'null' and json.loads(a).get('how') not in ('skipped', 'cleared')]


def shape(i, N={}):
    """full outlines for Review; read at the first use"""
    if not N:
        from near import Shapes
        J = json.loads(gzip.decompress(SHAPES))
        N.update(ink={s[0]: s[3] for s in J['shapes']}, lib=Shapes({k: l[2] for k, l in zip(J['ids'], J['lib'])}, alphabet()))
    r = book() and book().row(i)                             # any copy of the book, as it stands now
    return r['d'] if r and (i in book().M.rows or i not in N['ink']) else N['ink'][i], N['lib'], [(j, p) for j, _, p in around(i)]


def symbol(q):
    if book():
        return book().lens(int(q['sym']), bool(q.get('full'))) if q.get('lens') else book().symbol(q)
    a, s = alphabet(), int(q['sym'])                         # no copies known: the symbol alone
    return dict(symbol=a.rows[a.at[s]], sources=[dict(who=w, copies=0, said=[]) for w in ('All', 'You')], total=0, copies=[], window=[60, -112, 120, 194])


def likeness(m):
    """how near a piece of ink, given as a mask, comes to any symbol of the book"""
    from copies import borders
    from meant import X0, Y0
    P = [[(float(x) - X0, float(y) - Y0) for x, y in q] for q in borders(m)]
    return alphabet().nearest(P)[1] if P else None


def around(i, N={}):
    """the other ink in the window of a shape: [[id, line, outline], ...]"""
    if not N:
        f = os.path.join(P, 'around.json.gz')
        N.update(json.loads(gzip.decompress(open(f, 'rb').read())) if os.path.exists(f) else {'none': []})
    if book():                                               # as the corrections of master mode leave it
        return book().around(i)
    return N.get(str(i), [])


def practice():
    """while a file named practice lies in the folder, commits are only practice: marked, and left out of the export"""
    return os.path.exists(os.path.join(P, 'practice'))


def db():
    c = sqlite3.connect(DB, timeout=20)
    c.execute('create table if not exists answers(n integer primary key autoincrement, id integer, at text, page text, line integer, place_in_line integer, how text, letters text, answer text)')
    return c


class Handler(http.server.BaseHTTPRequestHandler):
    def out(self, b, kind='application/json; charset=utf-8', code=200, packed=False, keep=False):
        self.send_response(code)
        if packed:
            self.send_header('Content-Encoding', 'gzip')
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'private, max-age=31536000, immutable' if keep else 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        if practice():
            self.send_header('X-Practice', '1')
        self.end_headers()
        self.wfile.write(b)

    def ours(self):
        """only pages of this very site may talk to us"""
        h, o = self.headers.get('Host', ''), self.headers.get('Origin')
        return h in HOSTS and (o is None or o in (f'http://{h}', f'https://{h}'))

    def do_GET(self):
        if not self.ours():
            return self.out(b'{}', code=403)
        p = self.path.split('?')[0]
        if re.fullmatch(r'/bug/[\w-]{12}', p):                    # has the reply to this report come?
            return self.out(json.dumps(dict(said=bugs().said('', p[5:]))).encode())
        if p == '/':
            h = open(os.path.join(here, 'app.html'), encoding='utf8').read().replace('SHAPES_AT', f'/shapes-{VER}').replace('PROJECT', VER)
            return self.out(gzip.compress(h.encode()), 'text/html; charset=utf-8', packed=True)
        if p == f'/shapes-{VER}':
            return self.out(SHAPES, packed=True, keep=True)
        m = re.fullmatch(r'/photo/(\d+)p(\d{1,3})(?:x(\d{3}))?\.webp', p)
        if m:                                                     # the paper behind the ink, wide enough for the whole page; the width of the shape comes from the page (sheet in app.html)
            w, r = int(m[2]), book() and book().row(int(m[1]))
            x = min(700, max(w / 2 + 95, 175, int(m[3] or 0)))      # a wide screen asks for more of the line
            b = r and book().photo(r['id'], (w / 2 - x, -250, 2 * x, 480 if x > max(w / 2 + 95, 175) else 400), 2.4 if x < 420 else 2.)
            return self.out(b, 'image/webp', keep=True) if b else self.out(b'not here', 'text/plain', 404)
        m = re.fullmatch(r'/photo/(\d+w?)\.webp', p)
        if m:
            f = os.path.join(P, 'photos', m[1] + '.webp')
            if os.path.exists(f):
                return self.out(open(f, 'rb').read(), 'image/webp', keep=True)
            i = int(m[1].rstrip('w'))
            r = book() and book().row(i)
            b = r and book().photo(i, (-95, -120, r['w'] + 190, 215), 2.4)
            if b:
                return self.out(b, 'image/webp', keep=True)
        if p.startswith('/around/') and p[8:].isdigit():
            with LOCK:
                b = json.dumps([q[2] for q in around(int(p[8:]))]).encode()
            return self.out(gzip.compress(b), packed=True)
        m = re.fullmatch(r'/(copy|work)/(\d+)(\.webp)?', p)
        if m and book():
            if m[1] == 'copy':
                b = book().photo(int(m[2]))
                return self.out(b, 'image/webp', keep=True) if b else self.out(b'not here', 'text/plain', 404)
            b = book().shape(int(m[2]))
            return self.out(gzip.compress(json.dumps(b, ensure_ascii=False).encode()), packed=True) if b else self.out(b'{}', code=404)
        m = re.fullmatch(r'/(master|wide)(?:/(\d+)(\.webp)?)?', p)
        if m:
            b = book()
            if m[1] == 'master' and not m[2]:
                return self.out(gzip.compress(json.dumps(dict(on=bool(b), all=b.M.all() if b else [])).encode()), packed=True)
            r = b and m[2] and b.first(int(m[2]))
            if not r or r['x'] is None:
                return self.out(b'{}', code=404)
            if m[1] == 'wide':
                return self.out(b.photo(r['id'], (-110, -230, r['w'] + 220, 445), 2.2), 'image/webp', keep=True)
            return self.out(gzip.compress(json.dumps(dict(id=r['id'], line=r['line'], w=r['w'], first=b.write(b.near.absolute(r['d'])), now=b.M.of(r['id']), lines=b.lines(r), around=[dict(line=l, d=d) for _, l, d in b.around(r['id'], -230, 215)]), ensure_ascii=False).encode()), packed=True)
        if p == '/master-commits':                               # every correction of a master key, newest first
            return self.out(gzip.compress(json.dumps(book().M.commits() if book() else [], ensure_ascii=False).encode()), packed=True)
        if p == '/history':                               # every commit, newest first
            with LOCK:
                c = db()
                r = c.execute("select id, at, how, letters, answer from answers where how<>'skipped' order by n desc").fetchall()
                c.close()
            return self.out(json.dumps([dict(id=i, at=t, how=h, letters=l, answer=json.loads(a)) for i, t, h, l, a in r], ensure_ascii=False).encode())
        if p == '/answers':
            with LOCK:
                c = db()
                r = c.execute('select id, answer from answers where n in (select max(n) from answers where (? or coalesce(json_extract(answer,\'$.practice\'),0)=0) group by id)', (practice(),)).fetchall()
                c.close()
            return self.out(json.dumps({i: json.loads(a) for i, a in r}, ensure_ascii=False).encode())
        self.out(b'not here', 'text/plain', 404)

    def do_POST(self):
        n = int(self.headers.get('Content-Length') or 0)
        if not self.ours() or self.path not in ('/save', '/review', '/near', '/symbol', '/master', '/apart', '/kin', '/bug', '/trace') or not 0 < n < 2_000_000 or 'json' not in self.headers.get('Content-Type', ''):
            return self.out(b'{}', code=403)
        body = self.rfile.read(n)
        if self.path == '/master':                               # a correction of the reference itself (master.py)
            try:
                d = json.loads(body)
                b = book()
                r = b.M.save(int(d['id']), d['steps'], d.get('reading'), d.get('said'))
                b.changed()
                return self.out(json.dumps(r).encode())
            except Exception as e:
                return self.out(json.dumps({'error': type(e).__name__}).encode(), code=400)
        if self.path == '/trace':                                # taps, drags and the length of the visit, in a few bytes (visits.py)
            try:
                return self.out(json.dumps(dict(on=traces().add('', json.loads(body)))).encode())
            except Exception as e:
                return self.out(json.dumps({'error': type(e).__name__}).encode(), code=400)
        if self.path == '/bug':                                  # somebody tells of a mistake in the game (bugs.py)
            try:
                return self.out(json.dumps(dict(key=bugs().add('', json.loads(body)), reply=bugs().ready())).encode())
            except Exception as e:
                return self.out(json.dumps({'error': type(e).__name__}).encode(), code=429 if type(e).__name__ == 'Full' else 400)
        if self.path == '/kin':                                  # the families of the alphabet, arranged by hand (copies.py)
            try:
                return self.out(json.dumps(book().kin(json.loads(body)), ensure_ascii=False).encode())
            except Exception as e:
                return self.out(json.dumps({'error': type(e).__name__}).encode(), code=400)
        if self.path == '/apart':                                # this copy is not of this symbol (or it is, after all)
            try:
                d = json.loads(body)
                return self.out(json.dumps(book().goals(d) if 'like' in d else book().apart(d), ensure_ascii=False).encode())
            except Exception as e:
                return self.out(json.dumps({'error': type(e).__name__}).encode(), code=400)
        if self.path == '/symbol':                               # one symbol: its copies, what the cribs read, what the player did
            try:
                return self.out(gzip.compress(json.dumps(symbol(json.loads(body)), ensure_ascii=False, separators=(',', ':')).encode(), 5), packed=True)
            except Exception as e:
                return self.out(json.dumps({'error': type(e).__name__}).encode(), code=400)
        if self.path == '/near':                                 # the symbols of the book, the nearest first
            try:
                q = json.loads(body)
                if book():
                    book().own()                                 # the drawings of the player are part of the alphabet
                return self.out(gzip.compress(json.dumps(dict(order=book().order(q['order'])) if 'order' in q else book().film(str(q['film'])) if 'film' in q else book().table(q['table'], q.get('refs') or []) if 'table' in q else alphabet().ask(q), ensure_ascii=False, separators=(',', ':')).encode(), 5), packed=True)
            except Exception as e:
                return self.out(json.dumps({'error': type(e).__name__}).encode(), code=400)
        if self.path == '/review':                               # shows how a drawing will be read; keeps nothing
            try:
                from meant import review
                d = json.loads(body)
                with LOCK:
                    s = shape(int(d['id']))
                return self.out(json.dumps(review(d['answer'], *s, likeness=likeness)).encode())
            except Exception as e:
                return self.out(json.dumps({'error': type(e).__name__}).encode(), code=400)
        try:
            d = json.loads(body)
            i, a = int(d['id']), d['answer']
            a.pop('practice', None)
            if practice():
                a['practice'] = 1
            m, how = META.get(str(i)) or book().meta(i), str(a['how'])
            if not m:
                raise ValueError
            if how in ('draft', 'unfinished'):
                raise ValueError
        except Exception:
            return self.out(b'{}', code=400)
        with LOCK:
            c = db()
            with c:
                c.execute('insert into answers(id,at,page,line,place_in_line,how,letters,answer) values(?,?,?,?,?,?,?,?)',
                          (i, time.strftime('%Y-%m-%dT%H:%M:%S%z'), m['page'], m['line'], m['place_in_line'], how, str(a.get('letters', '')), json.dumps(a, ensure_ascii=False)))
            c.close()
        self.out(b'{"saved":true}')

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    db().close()
    threading.Thread(target=alphabet, daemon=True).start()
    http.server.ThreadingHTTPServer.allow_reuse_address = os.name != 'nt'
    s = http.server.ThreadingHTTPServer(('127.0.0.1', A.port), Handler)
    u = f'http://localhost:{A.port}/'
    print(f'Open {u}\nAnswers are kept in {DB}\nLeave this running while you play; Ctrl+C stops it.', flush=True)
    if A.open:
        threading.Timer(.6, lambda: webbrowser.open(u)).start()
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
