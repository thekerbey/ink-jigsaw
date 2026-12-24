"""Turn the answers of a project into training files.

  python export.py projects/mybook

training/answers.jsonl   one line per finished shape: date, place on the page, letters, pieces, drawings, groups, marks
training/letters.tsv     one row per loose shape put on the ink: where, how large, how far turned
training/drawings.tsv    one row per drawing (its strokes are in answers.jsonl)
training/marks.tsv       shapes marked: similar, no (not this one), none like this (its lookalikes cleared out), folded (only tidied
                         away together; not a claim that they are one letter)
training/line-images/    ink of each solved shape, black on white, with its letters in a .gt.txt beside it (needs named shapes;
                         the form kraken and other line readers train on)
training/drawings.npz    every drawing as the solid letter that was meant: gaps closed, outlines filled (see meant.py)
training/letters.npz     masks and letters of every piece, for small models that run without a graphics card
"""
import csv, gzip, json, os, sqlite3, sys
import numpy as np
from PIL import Image, ImageDraw
from meant import meant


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


def mask(P, w, s=.64, top=-105, h=128, pad=0):
    a = np.zeros((h, w), bool)
    for p in P:
        im = Image.new('1', (w, h))
        ImageDraw.Draw(im).polygon([(x * s + pad, (y - top) * s) for x, y in p], fill=1)
        a ^= np.asarray(im)
    return a


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    here = sys.argv[1]
    J = json.loads(gzip.decompress(open(os.path.join(here, 'shapes.json.gz'), 'rb').read()))
    M = json.load(open(os.path.join(here, 'meta.json'), encoding='utf8'))
    LIB = {i: l for i, l in zip(J['ids'], J['lib'])}
    INK = {s[0]: s for s in J['shapes']}
    rtl = J['cfg']['dir'] == 'rtl'
    c = sqlite3.connect(os.path.join(here, 'answers.sqlite'))
    R = c.execute("select id, at, how, answer from answers where n in (select max(n) from answers group by id) and how not in ('skipped', 'cleared') order by n").fetchall()
    O = os.path.join(here, 'training')
    os.makedirs(os.path.join(O, 'line-images'), exist_ok=True)
    for f in os.listdir(os.path.join(O, 'line-images')):
        os.remove(os.path.join(O, 'line-images', f))
    rows, L, DR, MK, X, Y, SOLID, WHICH, pairs = [], [], [], [], [], [], [], [], 0
    for i, at, how, ans in R:
        a, m = json.loads(ans), M[str(i)]
        t, x0 = m['line_pitch'] / 100, m['box'][0]
        pc = []
        for q in a.get('pieces', []):
            P = points(LIB[q['i']][2], q)
            xs = np.concatenate(P)[:, 0]
            pc.append(dict(letter=LIB[q['i']][0], shape=q['i'], x=q['x'], y=q['y'], width_times=q.get('sx', 1), height_times=q.get('sy', 1), turned=q.get('r', 0), corners_moved=q.get('k'), group=q.get('g', 0), page_x0=round(x0 + xs.min() * t), page_x1=round(x0 + xs.max() * t), _p=P))
        pc.sort(key=lambda p: p['page_x0'] + p['page_x1'], reverse=rtl)
        w = int(INK[i][2] * .64) + 34
        ink = mask(points(INK[i][3]), w, pad=16)
        for n, p in enumerate(pc, 1):
            v = np.zeros((128, 320), bool)
            v[:, :min(w, 320)] = (mask(p.pop('_p'), w, pad=16) & ink)[:, :320]
            X.append(v)
            Y.append(p['letter'])
            L.append([i, at, m['page'], m['line'], m['place_in_line'], n] + list(p.values()))
        letters = ''.join(p['letter'] for p in pc)
        for n, d in enumerate(a.get('drawings', []), 1):
            z = [u for s in d['strokes'] for u in s['p']]
            solid, d['meant'] = meant(d['strokes'], points(INK[i][3]))
            SOLID.append(solid)
            WHICH.append([i, n])
            DR.append([i, at, m['page'], m['line'], m['place_in_line'], n, d.get('g', 0), len(d['strokes']), d['meant']['drawn_as'], d['meant']['gaps_closed'], round(x0 + min(u[0] for u in z) * t), round(x0 + max(u[0] for u in z) * t), d.get('changed', '')])
        for kind, key in (('similar', 'similar_to'), ('no', 'not_these'), ('none like this', 'less_like')):
            MK += [[kind, i, z.get('at', at), m['page'], m['line'], m['place_in_line'], z['i'], LIB[z['i']][0], z.get('fit'), ''] for z in a.get(key, [])]
        for n, g in enumerate(a.get('folded', []), 1):
            MK += [['folded', i, g['at'], m['page'], m['line'], m['place_in_line'], z['i'], LIB[z['i']][0], '', n] for z in g['shapes']]
        rows.append(dict(id=i, date=at, result=how, letters=letters, **{k: v for k, v in m.items() if k != 'all_copies'}, pieces=pc, drawings=a.get('drawings', []), groups=a.get('groups', []), not_these=a.get('not_these', []), similar_to=a.get('similar_to', []), less_like=a.get('less_like', []), folded=a.get('folded', []), ink_covered_percent=a.get('covered'), all_copies=m['all_copies']))
        if how == 'pieces' and pc and all(p['letter'] for p in pc):
            f = os.path.join(O, 'line-images', str(i))
            Image.fromarray(np.where(ink, 0, 255).astype(np.uint8)).save(f + '.png')
            open(f + '.gt.txt', 'w', encoding='utf8').write(letters)
            pairs += 1
    with open(os.path.join(O, 'answers.jsonl'), 'w', encoding='utf8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    for name, head, body in (('letters', 'id date page line place_in_line number letter shape x y width_times height_times turned corners_moved group page_x0 page_x1', L),
                             ('drawings', 'id date page line place_in_line drawing group strokes drawn_as gaps_closed page_x0 page_x1 changed', DR),
                             ('marks', 'mark id date page line place_in_line shape letter fit_percent fold', MK)):
        with open(os.path.join(O, name + '.tsv'), 'w', encoding='utf8', newline='') as f:
            u = csv.writer(f, delimiter='\t')
            u.writerow(head.split())
            u.writerows(body)
    np.savez_compressed(os.path.join(O, 'letters.npz'), masks=np.array(X, bool).reshape(-1, 128, 320), letters=np.array(Y, dtype=str))
    w = max([z.shape[1] for z in SOLID] + [1])
    np.savez_compressed(os.path.join(O, 'drawings.npz'), masks=np.array([np.pad(z, ((0, 0), (0, w - z.shape[1]))) for z in SOLID], bool).reshape(-1, 300, w), which=np.array(WHICH, int).reshape(-1, 2), zero_at=[150, 140], units_per_line_pitch=100)
    print(f'{len(rows)} finished shapes, {len(L)} pieces, {len(DR)} drawings, {len(MK)} marks, {pairs} image and text pairs, in {O}')


if __name__ == '__main__':
    main()
