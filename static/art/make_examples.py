"""Builds the 'Spot the difference' example gallery for the ReGAIN page.

Reads selected examples from the examples folder (example.json + raw clips), compresses the clips
with macOS `avconvert` into static/videos/ex/, and writes the gallery HTML between
<!--ex:gallery--> ... <!--/ex:gallery--> in index.html.

Run:  python3 static/art/make_examples.py [path/to/project_page_examples]
"""
import html
import json
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'project_page_examples')
OUT = ROOT / 'static' / 'videos' / 'ex'
OUT.mkdir(parents=True, exist_ok=True)

def find(model_dir, bench_dir, pred):
    for d in sorted((SRC / model_dir / bench_dir).iterdir()):
        if d.is_dir() and (d / 'example.json').exists() and pred(json.load(open(d / 'example.json'))):
            return str(d.relative_to(SRC))
    raise SystemExit(f'no match in {model_dir}/{bench_dir}')

# (row, folder): four per row (2 x 2 grid), varied across models and as visual as possible.
# Vinoground is left out on purpose: the exported *_concat clips do not match the per-item answer key.
SELECTION = [
    ('backwards', 'Molmo2-8B/tempcompass/01_multi_choice_1051211272'),          # toast eaten / reappearing
    ('backwards', 'Molmo2-8B/tempcompass/00_multi_choice_1111657885'),          # people towards / away
    ('backwards', find('ArrowRL-Qwen2.5-VL-7B', 'tempcompass', lambda e: 'sun' in e['items'][0]['question'].lower())),
    ('backwards', 'ArrowRL-Qwen2.5-VL-7B/tempcompass/01_yes_no_1081734740'),    # leaf green -> yellow
    ('twins', 'Molmo2-8B/timeblind/01_group304'),                               # sprout taller / shorter
    ('twins', 'Qwen3.5-4B/timeblind/01_group475'),                              # racket flip: standing / walking
    ('twins', 'Molmo2-4B/timeblind/01_group383'),                               # battery charging
    ('twins', 'Qwen3.5-9B/timeblind/01_group316'),                              # strawberry green -> red
    ('motion', 'Molmo2-4B/tomato/00_206'),                                      # hand down then up
    ('motion', 'Molmo2-8B/tomato/02_267'),                                      # helicopter up then left
    ('motion', find('Qwen3.5-4B', 'tomato', lambda e: e.get('category') == 'rotation')),
    ('motion', 'InternVideo2.5-8B/tomato/02_1252'),                             # train speed
]

WILD = [
    ('wild', 'Molmo2-8B/video_index/02_ReXTime_230'),                           # after the javelin throw
    ('wild', 'Molmo2-4B/video_index/02_CameraMovementUnderstandingBUGoogle_3161'),  # camera: boom down
    ('wild', 'InternVideo2.5-8B/video_index/01_TOC-Bench_656'),                 # motorcycles come back into view
    ('wild', 'Molmo2-4B/video_index/00_AoTBench_4359'),                         # burnt tree, camera pans down
]
HAVE_FFMPEG = bool(shutil.which('ffmpeg'))
if HAVE_FFMPEG:
    SELECTION += WILD
else:
    print('NOTE: ffmpeg not found - skipping the Video-Index row (its clips are HEVC). `brew install ffmpeg` and re-run to add it.')

# one example, several models: (folders of the same benchmark item, index of the item to show)
MULTI = [
    (['Molmo2-4B/timeblind/00_group93', 'Molmo2-8B/timeblind/00_group93', 'Qwen3.5-9B/timeblind/00_group93'], 1),
    (['Qwen3.5-4B/tomato/00_373', 'LLaVA-OV2-8B/tomato/01_373', 'InternVideo2.5-8B/tomato/01_373'], 0),
    (['LLaVA-OV2-8B/tomato/00_673', 'InternVideo2.5-8B/tomato/00_673'], 0),
    (['Molmo2-4B/tomato/02_1021', 'Molmo2-8B/tomato/01_1021'], 0),                # hand moves down then up
]

def ok(x):
    return str(x).strip().lower() == 'true'

FFMPEG = shutil.which('ffmpeg')

def encode(src: pathlib.Path) -> str:
    """H.264 copy for the web. Sources can be HEVC or 1080p, so always transcode.
    Uses ffmpeg when installed (needed for the HEVC Video-Index clips), else macOS avconvert."""
    rel = src.relative_to(SRC)
    name = re.sub(r'[^A-Za-z0-9_.-]+', '_', '_'.join(rel.parts[:-1]) + '_' + rel.stem) + '_h264.mp4'
    dst = OUT / name
    if dst.exists():
        return 'static/videos/ex/' + name
    if FFMPEG:
        subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-i', str(src), '-an', '-vf', "scale='min(640,iw)':-2",
                        '-c:v', 'libx264', '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-crf', '27', '-preset', 'slow',
                        '-movflags', '+faststart', str(dst)], check=True, capture_output=True)
    else:
        subprocess.run(['avconvert', '-s', str(src), '-p', 'Preset640x480', '-o', str(dst), '--replace'],
                       check=True, capture_output=True)
        if dst.stat().st_size > 3_000_000:
            tmp = dst.with_suffix('.m4v')       # same MPEG-4 container; this preset only writes .m4v
            subprocess.run(['avconvert', '-s', str(src), '-p', 'PresetAppleM4VCellular', '-o', str(tmp), '--replace'],
                           check=True, capture_output=True)
            tmp.replace(dst)
    return 'static/videos/ex/' + name

esc = html.escape
MODEL_LABEL = {'ArrowRL-Qwen2.5-VL-7B': 'ArrowRL (Qwen2.5-VL-7B)', 'LLaVA-OV2-8B': 'LLaVA-OneVision-2-8B'}

def options_from(q):
    """Split 'Question? Option A: x. Option B: y.' or lettered lines into (stem, {letter: text})."""
    q = q.replace('\n', ' ')
    m = re.split(r'\s*(?:Option|Sentence) ([A-F]):\s*', q)
    if len(m) > 1:
        stem, opts = m[0].strip(), {}
        for i in range(1, len(m), 2):
            opts[m[i]] = m[i + 1].strip().rstrip('.')
        return stem, opts
    m = re.split(r'\s+([A-F])\.\s+', ' ' + q)
    if len(m) > 1:
        stem, opts = m[0].strip(), {}
        for i in range(1, len(m), 2):
            opts[m[i]] = re.sub(r"Answer with the option.*$", '', m[i + 1]).strip().rstrip('.')
        return stem, opts
    return q.strip(), {}

def letter(raw):
    m = re.search(r'\b([A-F])\b', str(raw))
    return m.group(1) if m else None

def short_answer(raw, opts):
    r = str(raw).strip().strip('{}').strip()
    if r.lower() in ('yes', 'no'):
        return r.capitalize()
    L = letter(r)
    if L and L in opts:
        return opts[L]
    return re.sub(r"^[A-F][.:']*\s*", '', r).strip(" '\"").rstrip('.')

def chip(text, good, neutral=False, L=None):
    cls = 'neutral' if neutral else ('ok' if good else 'bad')
    mark = '<i class="mk">✓</i>' if good else '<i class="mk">✗</i>'
    lt = f'<b class="al">{L}</b>' if L else ''
    return f'<span class="ans {cls}">{lt}<span class="at">{esc(text)}</span>{mark}</span>'

POSTERS = []

def vid(path, label):
    poster = path.replace('static/videos/ex/', 'static/images/ex/').replace('.mp4', '.jpg')
    POSTERS.append((path, poster))
    return (f'<figure class="exv"><video data-src="{path}" poster="{poster}" muted loop playsinline preload="none"></video>'
            f'<figcaption>{label}</figcaption></figure>')

def head(e):
    m = MODEL_LABEL.get(e['model'], e['model'])
    return f'<div class="exh"><span class="exm">{esc(m)}</span><span class="exb">{esc(e["benchmark"])}</span></div>'

def card_pair(e, labels, hook):
    """TimeBlind / TempCompass: two clips, one question, answers per clip for baseline and ReGAIN."""
    it = e['items']
    if e['benchmark'] == 'TimeBlind':
        # pick the question where the baseline gives both videos the same answer
        pairs = [(it[0], it[1]), (it[2], it[3])]
        same = [p for p in pairs if str(p[0]['frozen'].get('parsed', p[0]['frozen']['raw'])).lower()
                == str(p[1]['frozen'].get('parsed', p[1]['frozen']['raw'])).lower()
                and not (ok(p[0]['frozen']['correct']) and ok(p[1]['frozen']['correct']))]
        a, b = (same or pairs)[0]
    else:
        a, b = it[0], it[1]
    stem, opts = options_from(a['question'])
    vids = vid(encode(SRC / a['video']), labels[0]) + vid(encode(SRC / b['video']), labels[1])
    long_opts = bool(opts) and max(len(v) for v in opts.values()) > 24
    def row(who):
        cells = ''
        for x in (a, b):
            r = x[who]
            good = ok(r['correct'])
            raw = r.get("parsed", r["raw"]) if e["benchmark"] == "TimeBlind" else r["raw"]
            L = letter(raw) if opts else None
            txt = '' if (long_opts and L in opts) else short_answer(raw, opts)
            cells += f'<td>{chip(txt, good, neutral=(who == "frozen" and good), L=L if L in opts else None)}</td>'
        return cells
    opt_html = ''.join(f'<li><b>{k}</b> {esc(v)}</li>' for k, v in opts.items()) if opts else ''
    return f'''<article class="exc">{head(e)}
          <div class="exvids two">{vids}</div>
          <p class="exq">{esc(stem)}</p>{f'<ul class="exo">{opt_html}</ul>' if opt_html else ''}
          <table class="ext"><tr><th></th><th>{labels[0]}</th><th>{labels[1]}</th></tr>
            <tr><th>Baseline</th>{row('frozen')}</tr>
            <tr class="us"><th>+ ReGAIN</th>{row('ours')}</tr></table></article>'''

def card_multi(folders, idx):
    """The same benchmark item on several models: one clip, one question, each model before -> after."""
    es = [json.load(open(SRC / f / 'example.json')) for f in folders]
    x0 = es[0]['items'][idx]
    stem, qopts = options_from(x0['question'])
    v = vid(encode(SRC / x0['video']), '')
    rows = ''
    for e in es:
        x = e['items'][idx]
        opts = x.get('options') or qopts
        cells = ''
        for who in ('frozen', 'ours'):
            r = x[who]
            raw = r.get('parsed', r['raw'])
            L = letter(raw) if opts else None
            txt = opts.get(L) if (L and L in opts) else short_answer(raw, opts)
            cells += f'<td>{chip(str(txt).rstrip("."), ok(r["correct"]), L=L if (L and L in opts) else None)}</td>'
        rows += f'<tr><th>{esc(MODEL_LABEL.get(e["model"], e["model"]))}</th>{cells}</tr>'
    n = len(es)
    return f'''<article class="exc">
          <div class="exh"><span class="exm">{n} models</span><span class="exb">{esc(es[0]["benchmark"])}</span></div>
          <div class="exvids one">{v}</div>
          <p class="exq">{esc(stem)}</p>
          <table class="ext multi"><tr><th></th><th>Baseline</th><th>+ ReGAIN</th></tr>{rows}</table></article>'''

def card_motion(e):
    """TOMATO: one clip, the right answer vs the baseline's pick."""
    x = e['items'][0]
    opts = x.get('options') or {}
    fz, us = x['frozen'], x['ours']
    ftxt = opts.get(fz.get('parsed'), short_answer(fz['raw'], opts))
    utxt = opts.get(us.get('parsed'), short_answer(us['raw'], opts))
    v = vid(encode(SRC / x['video']), '')
    return f'''<article class="exc">{head(e)}
          <div class="exvids one">{v}</div>
          <p class="exq">{esc(x['question'])}</p>
          <div class="exans"><div><span class="who">Baseline</span>{chip(str(ftxt).rstrip('.'), ok(fz['correct']), L=fz.get('parsed') if fz.get('parsed') in opts else None)}</div>
            <div class="us"><span class="who">+ ReGAIN</span>{chip(str(utxt).rstrip('.'), ok(us['correct']), L=us.get('parsed') if us.get('parsed') in opts else None)}</div></div></article>'''

ROWS = {
    'backwards': ('Now play it <em>backwards</em>', 'The same clip, forward and reversed. The right answer flips; the baseline\'s doesn\'t.'),
    'twins': ('Twins with <em>opposite</em> answers', 'Two look-alike videos, one question, opposite answers. The baseline answers both the same.'),
    'motion': ('Follow the <em>motion</em>', 'Direction, order and speed only exist across time.'),
    'wild': ('Out in the <em>wild</em>', 'Longer, more varied videos from Video-Index.'),
    'multi': ('One question, <em>several</em> models', 'The same fix shows up across model families.'),
}

cards = {k: [] for k in ROWS}
for row, folder in SELECTION:
    e = json.load(open(SRC / folder / 'example.json'))
    if row == 'backwards':
        cards[row].append(card_pair(e, ('▶ forward', '◀ reversed'), ''))
    elif row == 'twins':
        cards[row].append(card_pair(e, ('video 1', 'video 2'), ''))
    else:
        cards[row].append(card_motion(e))
    print('ok', row, folder)
for folders, idx in MULTI:
    cards['multi'].append(card_multi(folders, idx))
    print('ok multi', folders[0].split('/', 1)[1], len(folders), 'models')

gallery = '<div class="exg">\n'
for k, (title, sub) in ROWS.items():
    if not cards[k]:
        continue
    gallery += (f'      <div class="exrow reveal"><div class="exrh"><h3>{title}</h3><p>{sub}</p></div>\n'
                f'        <div class="excards">\n          ' + '\n          '.join(cards[k]) + '\n        </div></div>\n')
gallery += ('      <p class="exnote">Selected examples where ReGAIN fixes the baseline on the same model. '
            '✓ correct · ✗ wrong.</p>\n    </div>')

(ROOT / 'static' / 'images' / 'ex').mkdir(parents=True, exist_ok=True)
todo = [x for pair in POSTERS for x in (str(ROOT / pair[0]), str(ROOT / pair[1]))]   # always refresh posters
if todo:
    subprocess.run(['swift', str(ROOT / 'static' / 'art' / 'poster.swift'), *todo], check=True, capture_output=True)

p = ROOT / 'index.html'
s = p.read_text()
s, n = re.subn(r'<!--ex:gallery-->.*?<!--/ex:gallery-->', f'<!--ex:gallery-->{gallery}<!--/ex:gallery-->', s, flags=re.S)
print('gallery', 'updated' if n else 'MARKER MISSING')
p.write_text(s)

used = {pathlib.Path(a).name for pair in POSTERS for a in pair}
for d in (OUT, ROOT / 'static' / 'images' / 'ex'):
    for f in d.iterdir():
        if f.suffix in ('.mp4', '.jpg') and f.name not in used:
            f.unlink(); print('pruned', f.name)
