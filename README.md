# Ink jigsaw

A puzzle for reading difficult handwriting. The ink is lifted off page images as outlines. You get one joined or unclear shape at a time, with its place on the page behind it, and fit loose letter shapes onto it, much like a jigsaw. Your answers are saved with their place on the page and can be turned into training data for handwriting readers such as [kraken](https://kraken.re).

It works on any script, from right to left or left to right. It needs no graphics card, and nothing leaves your computer.

## Try it

You need Python 3.10 or newer.

```
git clone https://github.com/thekerbey/ink-jigsaw
cd ink-jigsaw
python -m pip install -r requirements.txt
python demo.py
python build.py demo-pages -o projects/demo --title "Demo"
python server.py projects/demo --open
```

`demo.py` draws three pages of invented text, so you can try the game before using pages of your own.

## Use your own pages

Put page images in a folder and build a project:

```
python build.py my-pages -o projects/mybook --title "My manuscript" --direction rtl
python server.py projects/mybook --open
```

- Pages should be upright, with dark writing on lighter paper.
- Lines are found from the ink, which is enough for fairly straight pages. For curved or crowded pages, segment them first with kraken, eScriptorium or Transkribus, and put the PAGE or ALTO xml beside each image under the same name. The baselines in it are then used.
- Shapes that are both uncertain and crucial come first. The list button in the toolbar opens a table of all of them, which you can sort and filter by percentile. *Cruciality* is how often a shape stands next to doubtful shapes, *confidence* is how closely it matches the nearest loose shape, and *influence* is how many copies it stands for.

**Name the letters.** The loose shapes start without names, because the program does not know your script. Open `projects/mybook/library.html`, write a text file with one line per shape you know (number, tab, letter), and build again **into a new folder** with `--labels labels.tsv`. The numbers stay the same as long as the pages and settings do.

**Settings worth trying**

| Option | Meaning |
|---|---|
| `--widest 0.75` | widest loose shape, in line pitches. Wider pieces are taken for joined letters |
| `--alike 0.66` | how much two pieces must overlap to count as one symbol. Lower gathers more together |
| `--shapes 300` | how many shapes to solve |
| `--library 400` | how many loose shapes to choose from |

## Play

- **Drag** a loose shape onto the ink, and back to the shelf to take it off. Corners resize, the round handle turns. Unlock the small lock below a piece to pull one corner at a time and skew it. The *i* in the toolbar opens a guide to every button.
- **Draw** a letter yourself with the pen button, and press Done. Each drawing is a separate shape with its own colour. The drawing bar has a pen, an eraser (which touches one colour at a time, and offers the colours used so far) and a thickness slider. Tap an older drawing and then the marker to go on with its colour. Rough is fine: scribble inside the letter as if colouring it in, or outline it. The lines need not meet. Everything drawn before Done is one symbol. A drawing is read as a rough sign of where a symbol is and where its neighbours begin, not as its shape: the export turns it into a soft area and takes the shape from the ink inside it. Your strokes are kept as you drew them.
- Around each loose shape: **✓** looks like this: it moves to the Yes box and more like it come up; **✗** not this one; **−** clear out its lookalikes; **+** mark it, then press **Group** to fold several into one and shorten the list.
- **Group**, with nothing marked, joins pieces and drawings on the ink that belong together.
- **All symbols** (the four squares): every symbol the book itself gives, those that stand only once as well. No letters are assumed: symbols that look alike share a row, the nearest first. Nearness counts overlap, form (spread, slant, skewness, kurtosis, size, place on the line) and how often the guesses waver between two letters over the whole book. The same measure brings lookalikes to the front once a shape is laid on the ink.
- **The page of a symbol:** tap a symbol in the list, or tap a shape of the wheel twice. Its middle shape stands large at the top; under it one switch: All, each crib (an edition or another reader; the one that says most first), and You. Below are all its real examples. The eye shows one on the photograph right there; the pencil, or a tap, goes straight to working on it; "<" on the top bar, or Commit, goes back to the same place in the list. Cribs are only shown, never changed. Beside the symbol stand its measures, each with the average (confidence, cruciality, influence, use), and four views: where its copies stand on the line, their shapes laid on each other, how the ink is spread (skewness, kurtosis), and a map of all symbols. Each view opens large: drag, pinch or roll in it, tap a copy that stands out to edit it, or wander over the map from symbol to symbol. "More about it" lists what stands before and after it, what it resembles, and what else it could be.
- **Master mode (the key):** tap the outline or the writing lines and a key comes up. Here you correct the reference itself, not your own answer. The page is taller: swipe up or down to the line above or below. The marker says that ink belongs to the line you are on (on this line it also finds ink that was missed), the eraser that it should not be there. The symbols, the search, the review and the training files follow. The first outline is always kept, and "First outline" brings it back. Corrections are listed in `training/reference.jsonl`.
- **The wheel is a map of the shape:** at its start stand the likeliest shapes, by weight. The same shapes lie both ways from there; to the right first those like the letter on the right, to the left those like the letter on the left. The target button goes back to the start, the four squares open all symbols.
- **Back and Forward** go through everything that was done to a shape.
- **Double tap** a shape of the wheel to open the page of its symbol. On the ink a double tap does nothing; drag the shape back down first.
- **Symbols laid right on top of each other** get a soft link in `training/associations.tsv`, weighted by how far they coincide. It is not a group, and a small overlap gives none.
- **Your drawings join the alphabet:** each goes to the symbol it is near enough to, or opens a new one.
- **A:** type a letter next to the marker, or the whole shape in the top bar. Never needed. It is exported as `typed` and `typed_letter`.
- **Not sure?** Put letters on top of each other, or draw one over the other. They are kept as alternatives that are all valid, and exported as `arrangements` with equal weight.
- **Neighbours:** one shape is asked for, but the letters around it can be marked at the same time. Each mark is matched to the ink it lies on and exported in `neighbours.tsv`. If someone uses one colour for several letters, the export guesses from the spacing where one ends and the next begins. Marks where the program found no ink are listed in `not_seen.tsv`, because the player may have seen something it missed. Players can be wrong too: where two colours run on into each other, `maybe_one.tsv` notes that they may be one symbol, and the answer itself is left as it is. Every answer in `answers.jsonl` carries `readings`, the ways it can be taken, with weights that add up to 1; train with them as soft targets.
- **Review** shows how your pieces and drawings will be read before you save: the ink each letter takes, the area a drawing points to, and ink that nothing has claimed. It turns slowly between what the player drew and how it was read (a border round each letter, with crosses through it), both on the picture and in black and white without it. Swipe to turn by hand; the two icons choose the picture or black and white.
- **Commit** saves and goes on. If a drawing is hard to read, it first shows how it was read, so that it can be edited; a second Commit always goes through. While you have done nothing the button says **Skip**, which saves nothing. Unfinished work stays in your browser until you commit.
- To let people practise first, put an empty file named `practice` in the project folder. Commits are then marked as practice and left out of the export; delete the file to start for real.
- The clock in the toolbar lists all your commits. Pick one to see it again, change it, and commit a new version; the old one is kept.
- Ctrl and scroll zooms, or pinch on a phone. The ribbed wheel turns through all the shapes, round and round.

## Get the training data

```
python export.py projects/mybook
```

This writes a `training` folder: every answer with its place on the page (`answers.jsonl`), tables of placed letters, drawings and marks, letter masks for small models (`letters.npz`), and image and text pairs for line readers. The pairs need named letters. Each answer also lists every other copy of the same symbol, so one answer can be applied to all of them, once you have checked that they really are alike.

## On a phone

The server answers only on its own computer and has no sign-in. **Do not open its port to the internet.** A private link such as [Tailscale](https://tailscale.com) lets your own phone reach it:

```
tailscale serve --bg --http=80 8793
python server.py projects/mybook --allow my-computer.my-tailnet.ts.net
```

Use the name that `tailscale serve` prints.

## Good to know

- No scores are shown while playing, so that they do not sway the reader. The builder's own fit for each marked shape is only written into the training files.
- Page images may be under copyright or a library's terms. `projects/` is kept out of git, so your pages and answers are not uploaded by accident.
- The builder is young. It has been tried on the invented demo pages; the game itself was first made for a 14th-century Hebrew-script manuscript, with shapes prepared by other tools.

## Licence

MIT, see [LICENSE](LICENSE).

**Cribs.** `python build.py pages -o projects/mine --crib "Smith 1954=smith.tsv"` adds how somebody else reads the ink: a tsv with page image, line, place in line, reading. It may be given several times. Projects built before this keep working, without the pages of symbols.

## What is recorded

Everything stays on the computer that runs the jigsaw, in the folder of the project. Besides the answers these are: `trace.sqlite`, the visits with their length, device and screen, and every tap, drag and scroll as a few bytes (no pictures, nothing that is typed; `python visits.py projects/mybook` shows it), and `bugs.sqlite`, the reports sent with the bug button together with the last steps before them (`python bugs.py projects/mybook`). If others play on your computer, tell them so. A report is answered with fixed words. If you want a short written reply instead, run `python -m pip install anthropic` and then `python bugs.py key` and paste a key for the Claude API: the words of the report, and nothing else, are then sent to Claude Haiku. The key stays in `reply.json`, which git ignores.
