"""Build an ink jigsaw from page images.

  python build.py PAGES -o projects/mybook --title "My manuscript" --direction rtl

PAGES is a folder of page images (jpg, png, tif, webp). If a PAGE or ALTO xml file with the same name lies beside
an image (kraken, eScriptorium and Transkribus can write them), its baselines are used; otherwise lines are found
from the ink. The ink is lifted off the page, every separate piece becomes an outline, alike pieces are gathered
into symbols, and the symbols that are least certain and stand for the most copies come first in the game.
"""
import argparse, collections, gzip, json, os, re, sys, xml.etree.ElementTree as ET
import sqlite3
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import fftconvolve, find_peaks
from skimage.filters import threshold_sauvola
from skimage.measure import find_contours, label, regionprops

LOW = 21                       # height of the writing line on the board; 100 units are one line pitch
S, TOP, H, W = .24, -105, 48, 96   # small pictures used to compare shapes


def baselines(path):
    """baselines of a PAGE or ALTO file: a list of point lists"""
    out = []
    for e in ET.parse(path).getroot().iter():
        t = e.tag.split('}')[-1]
        s = e.get('points') if t == 'Baseline' else e.get('BASELINE') if t == 'TextLine' else None
        v = [float(x) for x in re.findall(r'-?\d+\.?\d*', s or '')]
        if len(v) >= 4 and len(v) % 2 == 0:
            out.append(sorted(zip(v[::2], v[1::2])))
    return sorted(out, key=lambda p: np.mean([y for _, y in p]))


def guess_lines(ink):
    """writing lines from the ink alone, for pages that are roughly straight"""
    r = gaussian_filter1d(ink.sum(1).astype(float), max(2, ink.shape[0] / 400))
    f = np.abs(np.fft.rfft(r - r.mean(), 4 * len(r)))
    k = np.arange(len(f)) / 4
    ok = (k >= 4) & (k <= 90)
    pitch = len(r) / k[ok][f[ok].argmax()]
    pk, _ = find_peaks(gaussian_filter1d(r, pitch * .12), distance=pitch * .6, height=r.max() * .15)
    out = []
    for p in pk:                                          # the writing line is where the ink thins out below the body of the letters
        q = r[p:p + int(pitch * .5) + 1]
        d = int(np.argmax(q < q[0] * .5)) if (q < q[0] * .5).any() else int(pitch * .2)
        out.append([(0, p + d), (ink.shape[1], p + d)])
    return out


def thin(p, e=.45):
    keep, st = {0, len(p) - 1}, [(0, len(p) - 1)]
    while st:
        a, b = st.pop()
        (x0, y0), (x1, y1) = p[a], p[b]
        n, m, k = float(np.hypot(x1 - x0, y1 - y0)), 0, None
        for i in range(a + 1, b):
            d = abs((x1 - x0) * (y0 - p[i][1]) - (x0 - p[i][0]) * (y1 - y0)) / n if n else float(np.hypot(p[i][0] - x0, p[i][1] - y0))
            if d > m:
                m, k = d, i
        if m > e:
            keep.add(k)
            st += [(a, k), (k, b)]
    return [p[i] for i in sorted(keep)]


def path(polys):
    return ''.join('M' + 'L'.join(f'{x:.0f} {y:.0f}' for x, y in p) + 'Z' for p in polys)


def picture(polys):
    a = np.zeros((H, W), bool)
    for p in polys:                                       # even-odd, so that holes stay open
        im = Image.new('1', (W, H))
        ImageDraw.Draw(im).polygon([(x * S, (y - TOP) * S) for x, y in p], fill=1)
        a ^= np.asarray(im)
    return a


def read_page(f):
    im = ImageOps.exif_transpose(Image.open(f)).convert('RGB')
    g = np.asarray(im.convert('L'))
    ink = g < threshold_sauvola(g, window_size=max(25, g.shape[1] // 40 * 2 + 1), k=.2)
    x = next((q for q in (os.path.splitext(f)[0] + e for e in ('.xml', '.alto.xml', '.page.xml')) if os.path.exists(q)), None)
    L = (baselines(x) if x else []) or guess_lines(ink)
    if not L:
        return im, [], 0
    mid = np.array([np.mean([y for _, y in l]) for l in L])
    gaps = np.diff(np.sort(mid))
    pitch = float(np.median(gaps[gaps > np.median(gaps) * .4])) if len(gaps) else g.shape[0] / 30
    out = []
    for r in regionprops(label(ink, connectivity=2)):
        y0, x0, y1, x1 = r.bbox
        h, w = (y1 - y0) / pitch, (x1 - x0) / pitch
        if r.area < (pitch * .07) ** 2 or max(h, w) < .1 or h > 2 or w > 3.8:
            continue
        cx, cy = (x0 + x1) / 2, r.centroid[0]
        base = np.array([np.interp(cx, *zip(*l)) for l in L])
        k = int(np.abs(cy - (base - .22 * pitch)).argmin())
        if abs(cy - (base[k] - .22 * pitch)) > .75 * pitch:
            continue
        P = []
        for c in find_contours(gaussian_filter(np.pad(r.image, 3).astype(float), min(.9, pitch / 60)), .5):
            q = [((b - 3) * 100 / pitch, (a - 3 + y0 - base[k]) * 100 / pitch + LOW) for a, b in c[:-1]]
            far = max(range(len(q)), key=lambda i: (q[i][0] - q[0][0]) ** 2 + (q[i][1] - q[0][1]) ** 2)
            q = thin(q[:far + 1])[:-1] + thin(q[far:] + q[:1])[:-1] if far else q
            if len(q) > 2:
                P.append(q)
        if P:
            out.append(dict(line=k + 1, box=[int(x0), int(y0), int(x1), int(y1)], base=float(base[k]), pitch=pitch, polys=P, w=round((x1 - x0) * 100 / pitch)))
    return im, out, pitch


def symbols(X, least):
    """gather alike pictures: each joins the first symbol it overlaps enough, or starts one"""
    lead, area, who = np.zeros((256, H * W), np.float32), np.zeros(256, np.float32), np.zeros(len(X), int)
    n = 0
    for i, x in enumerate(X):
        v = x.ravel().astype(np.float32)
        a = v.sum()
        if n:
            c = lead[:n] @ v
            s = c / (area[:n] + a - c + 1e-6)
            k = int(s.argmax())
            if s[k] >= least:
                who[i] = k
                continue
        if n == len(lead):
            lead, area = np.concatenate([lead, np.zeros_like(lead)]), np.concatenate([area, np.zeros_like(area)])
        lead[n], area[n], who[i] = v, a, n
        n += 1
    return who, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pages')
    ap.add_argument('-o', '--out', required=True, help='project folder to make')
    ap.add_argument('--title', default='Ink jigsaw')
    ap.add_argument('--direction', choices=('rtl', 'ltr'), default='ltr')
    ap.add_argument('--shapes', type=int, default=300, help='how many shapes to solve')
    ap.add_argument('--library', type=int, default=400, help='how many loose shapes to choose from')
    ap.add_argument('--alike', type=float, default=.66, help='overlap at which two pieces count as one symbol (0 to 1)')
    ap.add_argument('--widest', type=float, default=.75, help='widest loose shape, in line pitches; wider ones are taken for joined letters')
    ap.add_argument('--labels', help='tsv: symbol number, letter. see library.html in the project')
    ap.add_argument('--crib', action='append', default=[], metavar='NAME=FILE', help='how an edition or another reader reads the ink. tsv: page image, line, place in line, reading. may be given several times')
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, 'answers.sqlite')):
        sys.exit('This project already has answers. Build into a new folder, so that they keep matching their shapes.')
    F = sorted(f for f in os.listdir(a.pages) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp')))
    if not F:
        sys.exit('No page images in ' + a.pages)
    A = []
    for n, f in enumerate(F):
        im, o, pitch = read_page(os.path.join(a.pages, f))
        for z in o:
            z['page'] = f
        A += o
        print(f'{f}: {len(o)} pieces of ink, line pitch {pitch:.0f} dots', flush=True)
    if len(A) < 20:
        sys.exit('Too little ink found. Are the pages upright, and dark writing on light paper?')
    for f in F:                                           # place of each piece in its line, in reading order
        L = collections.defaultdict(list)
        [L[z['line']].append(z) for z in A if z['page'] == f]
        for q in L.values():
            q.sort(key=lambda z: z['box'][0] + z['box'][2], reverse=a.direction == 'rtl')
            for k, z in enumerate(q):
                z['place'] = k + 1
    X = [picture(z['polys']) for z in A]
    who, n = symbols(X, a.alike)
    M = collections.defaultdict(list)
    [M[int(k)].append(i) for i, k in enumerate(who)]
    face = {}                                             # the most ordinary copy stands for the symbol
    for k, m in M.items():
        q = np.stack([X[i] for i in m[:80]]).astype(np.float32)
        mean = q.mean(0)
        face[k] = m[int((np.minimum(q, mean).sum((1, 2)) / np.maximum(q, mean).sum((1, 2))).argmax())]
    names = {}
    if a.labels:
        for r in open(a.labels, encoding='utf8'):
            r = r.rstrip('\n').split('\t')
            if len(r) > 1 and r[0].isdigit():
                names[int(r[0])] = r[1].strip()
    order = sorted(M, key=lambda k: -len(M[k]))
    LIB = [k for k in order if A[face[k]]['w'] <= a.widest * 100 and (len(M[k]) > 1 or k in names)][:a.library]
    if len(LIB) < 12:
        LIB = [k for k in order if A[face[k]]['w'] <= a.widest * 100][:max(12, a.library)]
    B = np.stack([X[face[k]] for k in LIB]).astype(np.float32)
    area = B.sum((1, 2))
    wid = np.array([max(1, int(np.nonzero(b.any(0))[0].max()) + 1) for b in B])
    doubt = {}
    for k in order:
        v = X[face[k]].astype(np.float32)
        c = (B * v).sum((1, 2))
        s = c / (area + v.sum() - c + 1e-6)
        s[[i for i, q in enumerate(LIB) if q == k]] = 0
        doubt[k] = 1 - float(s.max())
    own = set(LIB)
    # a symbol is crucial when its copies often stand next to doubtful shapes: the doubt of the shapes on both sides of each copy, added up
    rows = collections.defaultdict(list)
    for i, z in enumerate(A):
        rows[z['page'], z['line']].append((z['place'], i))
    crucial = collections.Counter()
    for q in rows.values():
        q = [int(who[i]) for _, i in sorted(q)]
        for n_, k in enumerate(q):
            near = [doubt[x] for x in q[max(0, n_ - 1):n_] + q[n_ + 1:n_ + 2]]
            crucial[k] += sum(near) / len(near) if near else 0
    # first the shapes that are both unsure and crucial. the root is taken so that a common but clear letter does not lead
    T = sorted((k for k in order if k not in own), key=lambda k: -doubt[k] * crucial[k] ** .5)[:a.shapes]
    os.makedirs(os.path.join(a.out, 'photos'), exist_ok=True)
    shapes, full, meta = [], {}, {}
    byp = collections.defaultdict(list)
    [byp[A[face[k]]['page']].append(k) for k in T]
    for f, ks in byp.items():                             # photos, page by page
        im = ImageOps.exif_transpose(Image.open(os.path.join(a.pages, f))).convert('RGB')
        for k in ks:
            z = A[face[k]]
            p, x0 = z['pitch'] / 100, z['box'][0]
            q = (x0 - 95 * p, z['base'] + (-120 - LOW) * p, x0 + (z['w'] + 95) * p, z['base'] + (95 - LOW) * p)
            r = min(3, 330 / (100 * p)) if p else 1
            c = im.transform((max(1, int((q[2] - q[0]) * r)), max(1, int((q[3] - q[1]) * r))), Image.EXTENT, q, Image.BICUBIC, fillcolor=(255, 255, 255))
            c.save(os.path.join(a.out, 'photos', f'{k}.webp'), quality=50)
            d = ImageDraw.Draw(c)
            for u in z['polys']:
                d.line([((95 + x) * p * r, (120 + y) * p * r) for x, y in u + u[:1]], fill=(220, 30, 30), width=3)
            c.thumbnail((420, 300))
            c.save(os.path.join(a.out, 'photos', f'{k}w.webp'), quality=55)
    for rank, k in enumerate(T, 1):                       # where every loose shape fits best on the ink
        z = A[face[k]]
        t = X[face[k]].astype(np.float32)
        w = max(1, int(np.nonzero(t.any(0))[0].max()) + 1)
        pad = np.zeros((H + 6, w + W + 6), np.float32)
        pad[3:3 + H, 3:3 + w] = t[:, :w]
        C = fftconvolve(pad[None], B[:, ::-1, ::-1], mode='valid', axes=(1, 2))
        col = np.concatenate([[0], np.cumsum(pad.sum(0))])
        R = []
        for i, l in enumerate(LIB):
            c = C[i][:, :max(1, w - wid[i] + 7)]
            at = np.arange(c.shape[1])
            s = c / (area[i] + (col[np.minimum(at + wid[i], len(col) - 1)] - col[at])[None] - c + 1e-6)
            y, x = np.unravel_index(s.argmax(), s.shape)
            R.append((float(s[y, x]), i, int(round((x - 3) / S)), int(round((y - 3) / S)), int(round(100 * min(1, c[y, x] / area[i])))))
        R.sort(reverse=True)
        shapes.append([k, len(M[k]), z['w'], path(z['polys']), [v for _, i, x, y, f in R[:24] for v in (i, f, x, y)], [-95, -120, z['w'] + 190, 215], [round(100 * (1 - doubt[k])), round(crucial[k], 1), len(M[k])]])
        full[k] = shapes[-1][3]
        meta[k] = dict(page=z['page'], line=z['line'], place_in_line=z['place'], box=z['box'], line_pitch=round(z['pitch'], 2), copies=len(M[k]), doubt=round(doubt[k], 3), crucial=round(crucial[k], 2), rank=rank,
                       all_copies=[[A[i]['page'], A[i]['line'], A[i]['place'], A[i]['box']] for i in M[k]])
    near = {}                                             # the other ink in the window of each shape, so that neighbours can be marked too
    page = collections.defaultdict(list)
    [page[z['page']].append((i, z)) for i, z in enumerate(A)]
    for k in T:
        z = A[face[k]]
        s, o = 100 / z['pitch'], []
        for i, v in page[z['page']]:
            if i == face[k] or not (-95 < (v['box'][2] - z['box'][0]) * s and (v['box'][0] - z['box'][0]) * s < z['w'] + 95):
                continue
            q = [[((v['box'][0] + x * v['pitch'] / 100 - z['box'][0]) * s, (v['base'] + (y - LOW) * v['pitch'] / 100 - z['base']) * s + LOW) for x, y in u] for u in v['polys']]
            h = [y for u in q for _, y in u]
            if max(h) > -120 and min(h) < 95:
                o.append([i, v['line'], path(q)])
        near[k] = o
    open(os.path.join(a.out, 'around.json.gz'), 'wb').write(gzip.compress(json.dumps(near, separators=(',', ':')).encode(), 9))
    tops = [min(y for u in A[face[k]]['polys'] for _, y in u) for k in LIB]
    cfg = dict(title=a.title, dir=a.direction, low=LOW, high=round(float(np.median(tops))))
    lib = [[names.get(k, ''), A[face[k]]['w'], path(A[face[k]]['polys'])] for k in LIB]
    raw = json.dumps(dict(cfg=cfg, ids=LIB, lib=lib, shapes=shapes), ensure_ascii=False, separators=(',', ':')).encode()
    open(os.path.join(a.out, 'shapes.json.gz'), 'wb').write(gzip.compress(raw, 9))
    every = [[k, str(k), len(M[k]), names.get(k, ''), A[face[k]]['w'], path(A[face[k]]['polys'])] for k in order]
    open(os.path.join(a.out, 'symbols.json.gz'), 'wb').write(gzip.compress(json.dumps(every, ensure_ascii=False, separators=(',', ':')).encode(), 9))
    # every copy of every symbol, with its place on the page. the copy that stands for a symbol carries the number of the symbol
    f = os.path.join(a.out, 'copies.sqlite')
    if os.path.exists(f):
        os.remove(f)
    c = sqlite3.connect(f)
    c.execute('create table copy(id integer primary key, sym integer, side text, line text, k integer, n integer, x real, base real, pitch real, w integer, d text)')
    c.execute('create table crib(id integer, who text, reading text)')
    c.execute('create table about(name text, value text)')
    last, number = collections.Counter((z['page'], z['line']) for z in A), {}
    for i, z in enumerate(A):
        k = int(who[i])
        number[z['page'], z['line'], z['place']] = j = k if face[k] == i else 1_000_000 + i
        c.execute('insert into copy values(?,?,?,?,?,?,?,?,?,?,?)', (j, k, z['page'], f"{os.path.splitext(z['page'])[0]}.{z['line']}", z['place'], last[z['page'], z['line']], z['box'][0], z['base'] - LOW * z['pitch'] / 100, z['pitch'], z['w'], path(z['polys'])))
    cribs = []
    for s in a.crib:
        name, _, src = s.partition('=')
        n = 0
        for r in open(src, encoding='utf8'):
            r = r.rstrip('\n').split('\t')
            if len(r) > 3 and r[1].isdigit() and r[2].isdigit() and (r[0], int(r[1]), int(r[2])) in number:
                c.execute('insert into crib values(?,?,?)', (number[r[0], int(r[1]), int(r[2])], name, r[3]))
                n += 1
        cribs.append([name, n])
    c.execute('insert into about values(?,?)', ('cribs', json.dumps(sorted(cribs, key=lambda z: -z[1]), ensure_ascii=False)))
    c.execute('insert into about values(?,?)', ('cut', '.72'))
    c.execute('create table stat(sym integer primary key, confidence real, cruciality real, influence real, others text)')
    c.executemany('insert into stat values(?,?,?,?,?)', [(int(k), round(1 - doubt[k], 4), round(float(crucial[k]), 2), None, '[]') for k in order])
    for q in ('bysym on copy(sym)', 'byline on copy(line)', 'byside on copy(side, base)', 'bycopy on crib(id)'):
        c.execute('create index ' + q)
    c.commit()
    c.close()
    open(os.path.join(a.out, 'pages.txt'), 'w', encoding='utf8').write(os.path.abspath(a.pages))
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w', encoding='utf8'), ensure_ascii=False)
    with open(os.path.join(a.out, 'library.html'), 'w', encoding='utf8') as h:
        h.write('<!DOCTYPE html><meta charset="utf-8"><title>Loose shapes</title><style>body{font:14px system-ui;margin:20px}div{display:inline-block;width:92px;margin:5px;text-align:center}svg{height:74px;width:100%}</style><p>Every loose shape, with its symbol number and how many copies it stands for. To name them, write a file with lines of <b>number, tab, letter</b> and build again with --labels.</p>'
                + ''.join(f'<div><svg viewBox="-6 -80 {max(60, l[1] + 12)} 135"><path fill-rule="evenodd" d="{l[2]}"/></svg><b>{k}</b> {l[0]}<br>{len(M[k])}</div>' for k, l in zip(LIB, lib)))
    print(f'{len(A)} pieces of ink, {n} symbols; {len(shapes)} to solve, {len(LIB)} loose shapes. Now run: python server.py {a.out}')


if __name__ == '__main__':
    main()
