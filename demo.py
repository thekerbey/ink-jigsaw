"""makes a small invented manuscript, so the jigsaw can be tried without any pages of your own"""
import os, random
from PIL import Image, ImageDraw, ImageFilter, ImageFont
TEXT = 'the ink of a careful hand runs on and letters touch where the pen is quick so a reader must take them apart again and ask of every joined shape which strokes belong to which letter '.split()
rg = random.Random(3)
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, 'demo-pages'), exist_ok=True)
font = None
for f in ('timesi.ttf', 'DejaVuSerif-Italic.ttf', 'LiberationSerif-Italic.ttf', 'Times New Roman Italic.ttf'):
    try:
        font = ImageFont.truetype(f, 46)
        break
    except OSError:
        pass
font = font or ImageFont.load_default(46)
for n in range(3):
    im = Image.new('RGB', (1300, 1700), (233, 220, 192))
    d = ImageDraw.Draw(im)
    for r in range(22):
        x, y = 90 + rg.randint(-6, 6), 90 + r * 70
        while x < 1130:
            for c in rg.choice(TEXT):
                d.text((x, y + rg.choice((-1, 0, 0, 1))), c, font=font, fill=(58, 38, 24))
                x += d.textlength(c, font=font) - rg.choice((1, 2, 4, 6))      # now and then the letters touch
            x += 17
    im.filter(ImageFilter.GaussianBlur(.7)).save(os.path.join(here, 'demo-pages', f'page-{n + 1}.png'))
print('three pages in demo-pages')
