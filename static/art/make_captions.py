#!/usr/bin/env python3
"""Builds the captioning examples (DREAM-1K) in index.html between <!--ex:captions--> markers.

    python3 static/art/make_captions.py            # the selected examples (PICKS)
    python3 static/art/make_captions.py --random   # the randomly drawn examples (VPICKS)

If a clip named <video id>.mp4 (e.g. 103.mp4) is found in the example folder or in any of the clip
folders, the card plays the video; otherwise it flips through the sampled frames.

Each example folder holds details.json, judge_events.json and frames_video/frame_XX.png.
Every tick shown on the page is the benchmark judge's decision (judge_events.json), and every
quote is checked to be a verbatim excerpt of the model's caption.
"""
import html, json, os, pathlib, re, subprocess, sys
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
FRAMES = '--random' not in sys.argv
SRC = pathlib.Path(os.environ.get('DREAM1K_DIR', 'dream1k')).expanduser()
CAP = pathlib.Path(os.environ.get('EXAMPLES_DIR', 'project_page_examples')).expanduser() / 'captioning'
VSRC = next(iter(sorted(CAP.rglob('dream1k'))), CAP / 'dream1k')
OUT = ROOT / 'static/images/cap'
OUT.mkdir(parents=True, exist_ok=True)
VOUT = ROOT / 'static/videos/cap'
CLIPS = [CAP]

# folder, frames to show (in order), baseline quote, ReGAIN quote.  [[..]] marks the key phrase.
PICKS = [
    ('00_103', list(range(16)),
     'The left soldier then [[raises his hand and points]] toward the right soldier … The right soldier [[picks up a grenade]] and throws it',
     'The soldier on the left [[passes the grenade]] to the soldier on the right, who [[then throws it]] … while the soldier on the right [[covers his head]] with his hands.'),
    ('02_245', list(range(16)),
     'He then [[wakes up, sits up]], and looks around',
     'he [[lifts his head]] and looks around, then [[pushes himself up on his left arm]] … then [[turns his head]] to the left … The man [[then stands up]]'),
    ('06_782', list(range(16)),
     'They extend their hands toward each other, and their fingers touch, [[forming a heart shape]].',
     'They [[clasp hands]], then separate and [[raise their fists]] … The man on the left [[points his index finger]] at the man on the right, who points back'),
    ('03_389', list(range(16)),
     'a man in a military uniform … leans forward … with [[his hand resting on a brown cardboard box]].',
     '[[The box is opened to reveal]] a large, old-fashioned hand grenade … [[The scene then shifts]] to a man in a military uniform'),
]

# examples that ship with their clip: folder under VSRC, phrases to mark in the baseline / ReGAIN caption
VPICKS = [
    ('05_shorts_521', '', '[[stand in a row]] … [[the nearest skydiver jumps first, followed by the others]]'),
    ('02_movie_live_action_228', '', '[[leaning over it with her hands resting on its surface]] … [[gestures animatedly with his hands]]'),
]

esc = html.escape
norm = lambda s: re.sub(r'\s+', ' ', s.replace('‑', '-').replace('’', "'")).strip()

def quote(q: str, caption: str) -> str:
    """Verify each piece of the excerpt is verbatim, then render with the key phrases emphasised."""
    for piece in q.replace('[[', '').replace(']]', '').split('…'):
        assert norm(piece) in norm(caption), f'not verbatim: {piece!r}'
    out = esc(q).replace('[[', '<b>').replace(']]', '</b>')
    lead = '' if q[0].isupper() and not q.startswith('a man') else '… '
    tail = '' if q.rstrip().endswith('.') else ' …'
    return f'{lead}{out}{tail}'

def frame(folder: str, i: int) -> str:
    dst = OUT / f'{folder}_{i:02d}.jpg'
    if not dst.exists():
        im = Image.open(SRC / folder / 'frames_video' / f'frame_{i:02d}.png').convert('RGB')
        im.thumbnail((640, 640), Image.LANCZOS)
        im.save(dst, quality=74, optimize=True, progressive=True)
    return f'static/images/cap/{dst.name}'

def clip(folder: str, vid) -> pathlib.Path | None:
    for root in [SRC / folder] + CLIPS:
        for f in ([root / f'{vid}.mp4'] if root == SRC / folder else root.rglob(f'{vid}.mp4')):
            if f.exists():
                return f
    return None

def video(folder: str, src: pathlib.Path) -> str:
    """H.264 copy + poster, played by the same on-screen loader as the rest of the gallery."""
    VOUT.mkdir(parents=True, exist_ok=True)
    dst, poster = VOUT / f'{folder}_h264.mp4', OUT / f'{folder}_poster.jpg'
    if not dst.exists():
        subprocess.run(['avconvert', '-s', str(src), '-p', 'Preset640x480', '-o', str(dst), '--replace'], check=True, capture_output=True)
    if not poster.exists():
        subprocess.run(['swift', str(ROOT / 'static/art/poster.swift'), str(dst), str(poster)], check=True, capture_output=True)
    used.add(poster.name); vused.add(dst.name)
    return (f'<div class="exvids one"><figure class="exv"><video data-src="static/videos/cap/{dst.name}" '
            f'poster="static/images/cap/{poster.name}" muted loop playsinline preload="none"></video></figure></div>')

def full(caption: str, q: str) -> str:
    """Whole caption, with the key phrases of the excerpt marked."""
    out = esc(caption)
    for ph in re.findall(r'\[\[(.*?)\]\]', q):
        if esc(ph) in out:
            out = out.replace(esc(ph), f'<b>{esc(ph)}</b>', 1)
    return out

def load_frames(folder):
    d = json.load(open(SRC / folder / 'details.json'))
    ev = json.load(open(SRC / folder / 'judge_events.json'))['reference_events']
    assert d['models']['frozen']['model_id'] == 'allenai/Molmo2-4B'
    return dict(vid=d['video_id'], fcap=d['frozen_caption'], ocap=d['ours_caption'],
                events=[(e['event'], e['frozen']['hit'], e['ours']['hit']) for e in ev],
                hits=(d['scores']['frozen']['hit_recall'], d['scores']['ours']['hit_recall']), clip=clip(folder, d['video_id']))

def load_video(folder):
    d = json.load(open(VSRC / folder / 'example.json'))
    assert d['model'] == 'Molmo2-4B'
    fj, oj = d['frozen']['reference_events_judged'], d['ours']['reference_events_judged']
    assert [e['event'] for e in fj] == [e['event'] for e in oj]
    return dict(vid=d['idx'], fcap=d['frozen']['caption'], ocap=d['ours']['caption'],
                events=[(a['event'], a['judge'] == 'entailment', b['judge'] == 'entailment') for a, b in zip(fj, oj)],
                hits=(d['frozen']['reference_events_hit'], d['ours']['reference_events_hit']), clip=VSRC / folder / d['video'])

cards, used, vused = [], set(), set()
for folder, idx, qb, qo in (PICKS if FRAMES else [(f, None, b, o) for f, b, o in VPICKS]):
    d = load_frames(folder) if FRAMES else load_video(folder)
    ev = d['events']
    for q, c in ((qb, d['fcap']), (qo, d['ocap'])):
        if q: quote(q, c)                                   # highlighted phrases must be verbatim
    if d['clip']:
        media = video(folder, d['clip'])
    else:
        srcs = [frame(folder, i) for i in idx]
        used.update(pathlib.Path(s).name for s in srcs)
        thumbs = ''.join(
            f'<button type="button" class="capt{" on" if n == 0 else ""}" aria-label="Frame {n + 1} of {len(srcs)}">'
            f'<img src="{s}" alt="" loading="lazy" decoding="async"></button>' for n, s in enumerate(srcs))
        media = (f'<div class="capfb"><img class="capbig" src="{srcs[0]}" alt="Frames from the video, in order" loading="lazy" decoding="async">'
                 f'<div class="capstrip">{thumbs}</div></div>')
    rows, nb, no = '', 0, 0
    for n, (text, b, o) in enumerate(ev, 1):
        nb += b; no += o
        cell = lambda hit: f'<td class="{"y" if hit else "n"}">{"✓" if hit else "–"}</td>'
        rows += f'<tr><th><i>{n}</i>{esc(text.rstrip("."))}</th>{cell(b)}{cell(o)}</tr>'
    assert f'{nb} / {len(ev)}' in d['hits'][0] and f'{no} / {len(ev)}' in d['hits'][1]
    cards.append(f'''          <article class="exc cap"><div class="exh"><span class="exm">Molmo2-4B</span><span class="exb">DREAM-1K</span></div>
          <div class="capl">{media}
          <table class="capev"><thead><tr><th>What actually happens</th><th>Baseline</th><th>+ ReGAIN</th></tr></thead><tbody>{rows}</tbody>
          <tfoot><tr><th>Events described</th><td>{nb} of {len(ev)}</td><td>{no} of {len(ev)}</td></tr></tfoot></table></div>
          <div class="capfull"><div class="capq"><figure class="base"><figcaption>Baseline caption</figcaption><blockquote>{full(d['fcap'], qb)}</blockquote></figure><figure class="us"><figcaption>+ ReGAIN caption</figcaption><blockquote>{full(d['ocap'], qo)}</blockquote></figure></div></div></article>''')

block = ('<!--ex:captions--><div class="exg capg">\n'
         '      <div class="exrow reveal"><div class="exrh"><h3>Now <em>describe</em> it</h3>'
         '<p>No options to pick from. Each model writes a free-form caption, and we tick the events it gets.</p></div>\n'
         '        <div class="excards">\n' + '\n'.join(cards) + '\n        </div></div>\n'
         '      <p class="exnote">Selected examples. Ticks are the benchmark judge\'s decisions against the reference events; '
         'averaged over DREAM-1K, caption F1 is preserved (26.2 → 26.5).</p>\n'
         '    </div><!--/ex:captions-->')

p = ROOT / 'index.html'
s = p.read_text()
if '<!--ex:captions-->' in s:
    s = re.sub(r'<!--ex:captions-->.*?<!--/ex:captions-->', lambda m: block, s, flags=re.S)
else:
    anchor = '<!--/ex:gallery-->'
    assert anchor in s
    s = s.replace(anchor, anchor + '\n    ' + block)
p.write_text(s)
for f in OUT.glob('*.jpg'):
    if f.name not in used:
        f.unlink()
if VOUT.exists():
    for f in VOUT.glob('*.mp4'):
        if f.name not in vused:
            f.unlink()
print('cards:', len(cards), '| with video:', len(vused), '| images:', len(used), '| kB:', sum(f.stat().st_size for f in OUT.glob('*.jpg')) // 1024)
