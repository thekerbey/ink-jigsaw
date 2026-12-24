"""Turn the answers of a project into training files.

  python export.py projects/mybook

training/answers.jsonl   one line per finished shape: date, place on the page, letters, pieces, drawings, groups, marks
training/letters.tsv     one row per loose shape put on the ink: where, how large, how far turned
training/drawings.tsv    one row per drawing (its strokes are in answers.jsonl)
training/neighbours.tsv  marks put on the ink around the shape that was asked for: which piece of ink, and what
training/not_seen.tsv    marks where the program found no ink: the player may be showing something it missed
                         answers.jsonl also gives arrangements: symbols put on top of each other are alternatives, every way equally valid. letters are then
                         written ab/cb, no image and text pair is made, and letters.npz gives each piece its weight
training/maybe_one.tsv   two colours whose strokes run on into each other: the answer stands, but they may be one symbol
training/marks.tsv       shapes marked: similar, no (not this one), none like this (its lookalikes cleared out), folded (only tidied
                         away together; not a claim that they are one letter)
training/line-images/    ink of each solved shape, black on white, with its letters in a .gt.txt beside it (needs named shapes;
                         the form kraken and other line readers train on)
training/drawings.npz    what each drawing means (see meant.py). a drawing is a rough sign of where a symbol is, not its shape. area: how likely
                         each place belongs to it, 0 to 255; ink: the ink it points to, use this as the shape; added: faded or missed ink that was outlined, use it too; drawn: the sketch itself
                         answers.jsonl gives every answer its readings with weights (they add up to 1), and drawings.npz has whole_symbol_weight:
                         how far a drawing can be taken as one whole symbol. train with these as soft targets: players can be mistaken
training/letters.npz     masks and letters of every piece, for small models that run without a graphics card
"""
import csv, gzip, json, os, sqlite3, sys
import numpy as np
from PIL import Image, ImageDraw
from meant import alone, arranged, laid_over, hard, maybe_one, meant, points, readings, scene, symbols_in, under, unseen, whose


def mask(P, w, s=.64, top=-105, h=128, pad=0):
    a = np.zeros((h, w), bool)
    for p in P:
        im = Image.new('1', (w, h))
        ImageDraw.Draw(im).polygon([(x * s + pad, (y - top) * s) for x, y in p], fill=1)
        a ^= np.asarray(im)
    return a


class Any(dict):
    """shapes that come with the game, and any other copy of the book that somebody worked on"""
    def __init__(self, given, find):
        super().__init__(given)
        self.find = find

    def __missing__(self, i):
        v = self.find(i)
        if v is None:
            raise KeyError(i)
        self[i] = v
        return v


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    here = sys.argv[1]
    J = json.loads(gzip.decompress(open(os.path.join(here, 'shapes.json.gz'), 'rb').read()))
    M = json.load(open(os.path.join(here, 'meta.json'), encoding='utf8'))
    LIB = {i: l for i, l in zip(J['ids'], J['lib'])}
    f = os.path.join(here, 'symbols.json.gz')                # shapes may also come from the whole alphabet of the book
    for r in json.loads(gzip.decompress(open(f, 'rb').read())) if os.path.exists(f) else []:
        LIB.setdefault(r[0], r[3:6])
    INK = {s[0]: s for s in J['shapes']}
    rtl = J['cfg']['dir'] == 'rtl'
    f = os.path.join(here, 'around.json.gz')
    NEAR = json.loads(gzip.decompress(open(f, 'rb').read())) if os.path.exists(f) else {}
    NB, UN, ONCE, TRUST, AS = [], [], [], [], []
    c = sqlite3.connect(os.path.join(here, 'answers.sqlite'))
    f = os.path.join(here, 'copies.sqlite')
    if os.path.exists(f):                                 # work may have started from any copy of a symbol
        import near
        import meant as meant_
        from copies import Copies
        at_ = lambda n: (lambda r: r and (r[0], json.loads(r[1])))(c.execute('select id, answer from answers where n=?', (n,)).fetchone())
        book = Copies(f, '', near, meant_, answer=at_, master=os.path.join(here, 'master.sqlite'))
        r_ = lambda i: book.row(i)
        INK = {i: [*s[:3], book.M.rows[i]['d'], *s[4:]] if i in book.M.rows else s for i, s in INK.items()}
        INK = Any(INK, lambda i: (lambda r: r and [i, 1, r['w'], r['d']])(r_(i)))
        M = Any(M, lambda i: (lambda m, r: m and dict(m, box=[r['x'], r['base'] - r['pitch'], r['x'] + r['w'] * r['pitch'] / 100, r['base'] + r['pitch']]))(book.meta(int(i)), r_(int(i))))
        NEAR = Any({}, lambda i: book.around(int(i)))     # as the corrections leave them
        LIB = Any(LIB, lambda i: (lambda z: z and [z[1], round(max(x for u in z[0] for x, _ in u)), book.write(z[0])])(book.was_drawn(i)))
    R = c.execute("select id, at, how, answer from answers where n in (select max(n) from answers where coalesce(json_extract(answer,'$.practice'),0)=0 group by id) and how not in ('skipped', 'cleared') order by n").fetchall()
    O = os.path.join(here, 'training')
    os.makedirs(os.path.join(O, 'line-images'), exist_ok=True)
    for f in os.listdir(os.path.join(O, 'line-images')):
        os.remove(os.path.join(O, 'line-images', f))
    LW = []
    rows, L, DR, MK, X, Y, SOLID, WHICH, pairs = [], [], [], [], [], [], [], [], 0
    lost = 0
    for i, at, how, ans in R:
        a = json.loads(ans)
        try:
            m = M[str(i)]
        except KeyError:                                  # a piece that a later correction has taken away again
            lost += 1
            continue
        t, x0 = m['line_pitch'] / 100, m['box'][0]
        # marks may lie on the neighbours too. each goes to the ink it lies on; only those on the shape itself answer for the shape
        ink_, around = points(INK[i][3]), [(j, points(p)) for j, _, p in (NEAR[str(i)] if str(i) in NEAR or hasattr(NEAR, 'find') else [])]
        ln, lines = {j: l for j, l, _ in (NEAR[str(i)] if str(i) in NEAR or hasattr(NEAR, 'find') else [])}, [d['strokes'] for d in a.get('drawings', [])]
        everything, parts = scene(lines, ink_, around)
        S = symbols_in(lines, ink_, around, {n for n, g in enumerate(a.get('drawings', [])) if g.get('ok')})                # one colour may hold several symbols
        for n, l in enumerate(lines, 1):
            UN += [[i, at, m['page'], m['line'], n, u['stroke'], round(x0 + u['box'][0] * t), round(x0 + u['box'][2] * t), *u['box'], u['off_our_ink']] for u in unseen(l, everything)]
        means = meant([s[2] for s in S], ink_, [points(LIB[q['i']][2], q) for q in a.get('pieces', [])], around)
        # symbols put on top of each other are alternatives, all equally valid
        every = a.get('pieces', [])
        W, arr, held, clash = arranged([points(LIB[q['i']][2], q) for q in every], means, S, everything)
        over = laid_over([points(LIB[q['i']][2], q) for q in every], means, S, everything, a.get('groups', []))
        AS += [[i, at, m['page'], m['line'], *[f"shape {every[z['piece'] - 1]['i']}" if 'piece' in z else f"drawing {i}.{z['drawing']}.{z['part']}" for z in (x, y)], *f.values()] for x, y, f in over]
        runs = maybe_one(lines, everything, clash)
        ways = readings(S, runs, {n + 1 for n, l in enumerate(lines) if hard(l, everything, parts) is not None})
        ONCE += [[i, at, m['page'], m['line'], *o['drawings'], o['gap'], o['bend'], o['our_ink_is_one_piece']] for o in runs]
        seen = [whose(under(points(LIB[q['i']][2], q), everything.shape[1]) & everything, parts) for q in a.get('pieces', [])]
        mine = lambda on: not on or any(r['shape'] == 0 and r['share_of_mark'] >= .3 for r in on)
        for kind, l, on in [('piece', LIB[q['i']][0], s) for q, s in zip(a.get('pieces', []), seen)] + [('drawing', '', z[3]['on']) for z in means]:
            NB += [[i, at, m['page'], ln[r['shape']], r['shape'], kind, l, r['share_of_shape'], r['share_of_mark']] for r in on if r['shape']]
        only = all(map(mine, seen)) and all(mine(z[3]['on']) for z in means)          # nothing lies on a neighbour
        a['pieces'] = [q for q, s in zip(a.get('pieces', []), seen) if mine(s)]
        own = any(mine(z[3]['on']) for z in means)
        if a['pieces'] or own:
            how = 'pieces and drawing' if a['pieces'] and own else 'pieces' if a['pieces'] else 'drawing'
        elif how in ('pieces', 'drawing', 'pieces and drawing'):
            how = 'neighbours only'
        pc = []
        for q in a.get('pieces', []):
            P = points(LIB[q['i']][2], q)
            xs = np.concatenate(P)[:, 0]
            pc.append(dict(letter=LIB[q['i']][0], weight=held[next(n for n, z in enumerate(every) if z is q)], shape=q['i'], x=q['x'], y=q['y'], width_times=q.get('sx', 1), height_times=q.get('sy', 1), turned=q.get('r', 0), corners_moved=q.get('k'), group=q.get('g', 0), page_x0=round(x0 + xs.min() * t), page_x1=round(x0 + xs.max() * t), _p=P))
        pc.sort(key=lambda p: p['page_x0'] + p['page_x1'], reverse=rtl)
        xs = np.concatenate(points(INK[i][3]))[:, 0]       # added ink may reach beyond the first outline
        w, pad = int((max(INK[i][2], xs.max()) - min(0, xs.min())) * .64) + 34, 16 - min(0, xs.min()) * .64
        ink = mask(points(INK[i][3]), w, pad=pad)
        for n, p in enumerate(pc, 1):
            v = np.zeros((128, 320), bool)
            v[:, :min(w, 320)] = (mask(p.pop('_p'), w, pad=pad) & ink)[:, :320]
            X.append(v)
            Y.append(p['letter'])
            LW.append(p['weight'])
            L.append([i, at, m['page'], m['line'], m['place_in_line'], n] + list(p.values()))
        own_ = {id(q) for q in a['pieces']}
        at_x = lambda q: np.concatenate(points(LIB[q['i']][2], q))[:, 0].mean()
        letters = '/'.join(dict.fromkeys(''.join(LIB[q['i']][0] for q in sorted((every[v] for v in w if v < len(every) and id(every[v]) in own_), key=at_x, reverse=rtl)) for w in W))
        drawings = [dict(a['drawings'][n], strokes=st, drawing=n + 1, part=k + 1, one_symbol_by=know) for n, k, st, know in S]
        for n, d in enumerate(drawings, 1):
            if d['part'] > 1:                             # a letter was typed for the whole drawing
                d.pop('text', None)
            z = [u for s in d['strokes'] for u in s['p']]
            d['meant'] = means[n - 1][3]
            SOLID.append(means[n - 1][:3] + (means[n - 1][4],))
            WHICH.append([i, d['drawing'], d['part']])
            d['whole_symbol_weight'] = alone(ways, [d['drawing'], d['part']])
            TRUST.append(d['whole_symbol_weight'])
            DR.append([i, at, m['page'], m['line'], m['place_in_line'], d['drawing'], d['part'], d['one_symbol_by'], d.get('text', ''), d.get('g', 0), len(d['strokes']), d['meant']['drawn_as'], d['meant']['exactness'], round(x0 + min(u[0] for u in z) * t), round(x0 + max(u[0] for u in z) * t), d.get('changed', '')])
        for kind, key in (('similar', 'similar_to'), ('no', 'not_these'), ('none like this', 'less_like')):
            MK += [[kind, i, z.get('at', at), m['page'], m['line'], m['place_in_line'], z['i'], LIB[z['i']][0], z.get('fit'), ''] for z in a.get(key, [])]
        for n, g in enumerate(a.get('folded', []), 1):
            MK += [['folded', i, g['at'], m['page'], m['line'], m['place_in_line'], z['i'], LIB[z['i']][0], '', n] for z in g['shapes']]
        each = not a['pieces'] and a.get('drawings') and all(d.get('text') for d in a['drawings']) and len(W) == 1
        letters = a.get('text') or letters or (a.get('letters', '') if any(d.get('text') for d in a.get('drawings', [])) else '')          # typed by somebody who knows it
        erased = hasattr(M, 'find') and i in book.M.gone  # the reference says now: this is no writing of this line
        rows.append(dict(id=i, date=at, result=how, letters=letters, typed=a.get('text', ''), erased=erased, **{k: v for k, v in m.items() if k != 'all_copies'}, pieces=pc, drawings=drawings, readings=ways, arrangements=arr, laid_over=[dict(symbols=[x, y], **f) for x, y, f in over], groups=a.get('groups', []), not_these=a.get('not_these', []), similar_to=a.get('similar_to', []), less_like=a.get('less_like', []), folded=a.get('folded', []), ink_covered_percent=a.get('covered'), all_copies=m.get('all_copies', [])))
        if letters and not erased and only and how != 'neighbours only' and (a.get('text') or each or how == 'pieces' and pc and len(W) == 1 and all(p['letter'] for p in pc)):
            f = os.path.join(O, 'line-images', str(i))
            Image.fromarray(np.where(ink, 0, 255).astype(np.uint8)).save(f + '.png')
            open(f + '.gt.txt', 'w', encoding='utf8').write(letters)
            pairs += 1
    if os.path.exists(os.path.join(here, 'copies.sqlite')):
        with open(os.path.join(O, 'apart.tsv'), 'w', encoding='utf8', newline='') as f:   # examples taken out of a symbol: votes, to be weighed
            u = csv.writer(f, delimiter='\t')
            u.writerow('copy symbol moved_to votes'.split())
            u.writerows([i, s, '' if g is None else g, len(v)] for (i, s, g), v in book.votes().items())
        with open(os.path.join(O, 'groups_made.tsv'), 'w', encoding='utf8', newline='') as f:   # the groups made of examples; apart.tsv says what stands in them
            u = csv.writer(f, delimiter='\t')
            u.writerow('group name width outline'.split())
            u.writerows([g, z[1], z[2], z[3]] for g, z in book.teams.items())
        with open(os.path.join(O, 'reference.jsonl'), 'w', encoding='utf8') as f:          # corrections of the reference (master mode)
            f.writelines(json.dumps(z, ensure_ascii=False) + '\n' for z in book.M.export())
    with open(os.path.join(O, 'answers.jsonl'), 'w', encoding='utf8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    for name, head, body in (('letters', 'id date page line place_in_line number letter weight shape x y width_times height_times turned corners_moved group page_x0 page_x1', L),
                             ('drawings', 'id date page line place_in_line drawing part one_symbol_by letter group strokes drawn_as exactness page_x0 page_x1 changed', DR),
                             ('neighbours', 'shown_with date page line piece kind letter share_of_piece share_of_mark', NB),
                             ('not_seen', 'shown_with date page line drawing stroke page_x0 page_x1 x0 y0 x1 y1 off_our_ink', UN),
                             ('maybe_one', 'shown_with date page line drawing_a drawing_b gap bend_degrees our_ink_is_one_piece', ONCE),
                             ('associations', 'id date page line one other weight share_of_smaller alike_in_place grouped_by_player', AS),
                             ('marks', 'mark id date page line place_in_line shape letter fit_percent fold', MK)):
        with open(os.path.join(O, name + '.tsv'), 'w', encoding='utf8', newline='') as f:
            u = csv.writer(f, delimiter='\t')
            u.writerow(head.split())
            u.writerows(body)
    np.savez_compressed(os.path.join(O, 'letters.npz'), masks=np.array(X, bool).reshape(-1, 128, 320), letters=np.array(Y, dtype=str), weight=np.array(LW, np.float32))
    w = max([z[0].shape[1] for z in SOLID] + [1])
    alike = lambda n, t: np.array([np.pad(z[n], ((0, 0), (0, w - z[n].shape[1]))) for z in SOLID], t).reshape(-1, 300, w)
    np.savez_compressed(os.path.join(O, 'drawings.npz'), drawn=alike(0, bool), area=alike(1, np.uint8), ink=alike(2, bool), added=alike(3, bool), which=np.array(WHICH, int).reshape(-1, 3), whole_symbol_weight=np.array(TRUST, np.float32), zero_at=[150, 140], units_per_line_pitch=100)
    print(f'{len(rows)} finished shapes, {len(L)} pieces, {len(DR)} drawings, {len(MK)} marks, {pairs} image and text pairs, in {O}' + (f'; {lost} answers left out, their piece is gone from the reference' if lost else ''))


if __name__ == '__main__':
    main()
