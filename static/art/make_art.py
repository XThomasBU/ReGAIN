"""Generates the stick-figure artwork for the ReGAIN page as inline-SVG snippets.

Run:  python3 static/art/make_art.py      (rewrites the <!--art:...--> blocks in index.html)
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
INK = '#2b2622'
ORANGE, PURPLE = '#f0a23b', '#8b6fd6'
BLUE, CORAL, GREEN, GREY = '#2f6fd6', '#e0533f', '#0e8a6d', '#c3bdb5'
HEAD_R = 11

# joints relative to the feet baseline (x right, y down)
POSES = {
    'stand':   dict(hip=(0, -25), neck=(0, -50), head=(0, -63),
                    arms=[[(0, -46), (-6, -35), (-8, -25)], [(0, -46), (6, -35), (8, -25)]],
                    legs=[[(0, -25), (-3, -12), (-6, 0)], [(0, -25), (3, -12), (6, 0)]]),
    'crouch':  dict(hip=(-3, -17), neck=(8, -39), head=(15, -50),
                    arms=[[(6, -36), (-3, -29), (-12, -24)], [(6, -36), (0, -27), (-8, -20)]],
                    legs=[[(-3, -17), (8, -10), (1, 0)], [(-3, -17), (11, -9), (6, 0)]]),
    'air':     dict(hip=(0, -48), neck=(7, -72), head=(13, -85),
                    arms=[[(5, -68), (-5, -63), (-14, -57)], [(5, -68), (-2, -60), (-10, -53)]],
                    legs=[[(0, -48), (12, -40), (3, -30)], [(0, -48), (14, -38), (6, -29)]]),
    'land':    dict(hip=(-2, -19), neck=(10, -40), head=(17, -51),
                    arms=[[(9, -37), (18, -33), (27, -31)], [(9, -37), (16, -31), (24, -28)]],
                    legs=[[(-2, -19), (8, -9), (4, 0)], [(-2, -19), (12, -9), (11, 0)]]),
    'scratch': dict(hip=(0, -25), neck=(0, -50), head=(0, -63),
                    arms=[[(0, -46), (-6, -35), (-8, -25)], [(0, -46), (12, -55), (11, -67)]],
                    legs=[[(0, -25), (-3, -12), (-6, 0)], [(0, -25), (3, -12), (6, 0)]]),
}

def fig(pose, x, y, color, s=1.0, mood='smile', opacity=1.0, limb=INK):
    P = POSES[pose]
    T = lambda p: f'{x + p[0] * s:.1f},{y + p[1] * s:.1f}'
    sw = 3.3 * s
    g = [f'<g opacity="{opacity}" fill="none" stroke="{limb}" stroke-width="{sw:.1f}" stroke-linecap="round" stroke-linejoin="round">']
    for l in P['arms'] + P['legs']:
        g.append(f'<polyline points="{" ".join(T(p) for p in l)}"/>')
    g.append(f'<line x1="{x + P["hip"][0] * s:.1f}" y1="{y + P["hip"][1] * s:.1f}" x2="{x + P["neck"][0] * s:.1f}" y2="{y + P["neck"][1] * s:.1f}" stroke="{color}" stroke-width="{sw * 2:.1f}"/>')
    hx, hy, r = x + P['head'][0] * s, y + P['head'][1] * s, HEAD_R * s
    g.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{r:.1f}" fill="#fff"/>')
    for ex in (2.6, 7.0):
        g.append(f'<circle cx="{hx + ex * s:.1f}" cy="{hy - 1.8 * s:.1f}" r="{1.5 * s:.2f}" fill="{limb}" stroke="none"/>')
    if mood == 'smile':
        g.append(f'<path d="M{hx + 2.2 * s:.1f} {hy + 3 * s:.1f} q {2.6 * s:.1f} {2.6 * s:.1f} {5.2 * s:.1f} 0" stroke-width="{1.5 * s:.1f}"/>')
    elif mood == 'o':
        g.append(f'<circle cx="{hx + 4.8 * s:.1f}" cy="{hy + 4 * s:.1f}" r="{1.6 * s:.1f}" stroke-width="{1.3 * s:.1f}"/>')
    elif mood == 'flat':
        g.append(f'<path d="M{hx + 2.4 * s:.1f} {hy + 4.2 * s:.1f} q {2.4 * s:.1f} {-1.4 * s:.1f} {4.8 * s:.1f} 0" stroke-width="{1.4 * s:.1f}"/>')
    g.append(f'<circle cx="{hx + 9.4 * s:.1f}" cy="{hy + 3 * s:.1f}" r="{2.1 * s:.1f}" fill="{color}" stroke="none" opacity=".4"/>')
    g.append('</g>')
    return ''.join(g)

hand = lambda x, y, txt, col, size=22, anchor='middle': f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Caveat, cursive" font-size="{size}" fill="{col}">{txt}</text>'
dash = lambda d, col: f'<path d="{d}" stroke="{col}" stroke-width="2" stroke-dasharray="1.5 6.5" fill="none" stroke-linecap="round"/>'
ground = lambda x0, x1, y: f'<path d="M{x0} {y} C {x0 + (x1 - x0) * .3} {y + 1.4}, {x0 + (x1 - x0) * .7} {y - 1.4}, {x1} {y}" stroke="#ddd8d1" stroke-width="2" fill="none" stroke-linecap="round"/>'

# 1 ── header margins: the video (left) and its temporal structure (right)
def film_strip():
    """A small tilted film strip: the jump in four numbered frames."""
    fw, fh, x0, y0 = 92, 58, 70, 16
    out = [f'<g transform="rotate(-6 115 120)">',
           f'<rect x="{x0 - 9}" y="{y0 - 5}" width="{fw + 18}" height="{4 * (fh + 6) + 4}" rx="6" fill="#2b2622"/>']
    for k in range(4 * 2 + 1):                                    # sprocket holes
        yy = y0 - 2 + k * (4 * (fh + 6)) / 8
        out.append(f'<rect x="{x0 - 6.5}" y="{yy:.1f}" width="4" height="3.6" rx="1" fill="#fff" opacity=".85"/>')
        out.append(f'<rect x="{x0 + fw + 2.5}" y="{yy:.1f}" width="4" height="3.6" rx="1" fill="#fff" opacity=".85"/>')
    for k, pose in enumerate(['stand', 'crouch', 'air', 'land']):
        y = y0 + k * (fh + 6)
        out.append(f'<rect x="{x0}" y="{y}" width="{fw}" height="{fh}" rx="4" fill="#fff"/>')
        lift = 12 if pose == 'air' else 0
        out.append(fig(pose, x0 + fw / 2 - 4, y + fh - 6 + lift, ORANGE, .52))
        out.append(f'<text x="{x0 + 6}" y="{y + 12}" font-family="DM Sans, sans-serif" font-size="9" font-weight="600" fill="{INK}">{k + 1}</text>')
    out.append('</g>')
    return ''.join(out)

def gram_doodle():
    """Hand-drawn 4x4 frame-by-frame similarity grid with the order kept on the diagonal."""
    c, x0, y0 = 30, 76, 56
    vals = [[1, .6, .1, -.3], [.6, 1, .5, 0], [.1, .5, 1, .55], [-.3, 0, .55, 1]]
    def col(v):
        if v >= 0:
            t = v; return f'rgb({int(255 - (255 - 224) * t)},{int(255 - (255 - 83) * t)},{int(253 - (253 - 63) * t)})'
        t = -v; return f'rgb({int(255 - (255 - 120) * t)},{int(255 - (255 - 160) * t)},{int(253 - (253 - 220) * t)})'
    out = ['<g transform="rotate(4 140 120)">']
    for i in range(4):
        for j in range(4):
            out.append(f'<rect x="{x0 + j * c + 1.5}" y="{y0 + i * c + 1.5}" width="{c - 3}" height="{c - 3}" rx="4" fill="{col(vals[i][j])}"/>')
    out.append(f'<rect x="{x0 - 2}" y="{y0 - 2}" width="{4 * c + 4}" height="{4 * c + 4}" rx="7" fill="none" stroke="{INK}" stroke-width="1.8"/>')
    for k in range(4):                                             # frame numbers on both axes
        out.append(f'<text x="{x0 + k * c + c / 2}" y="{y0 - 9}" text-anchor="middle" font-family="DM Sans, sans-serif" font-size="10" font-weight="600" fill="{INK}">{k + 1}</text>')
        out.append(f'<text x="{x0 - 10}" y="{y0 + k * c + c / 2 + 3.5}" text-anchor="middle" font-family="DM Sans, sans-serif" font-size="10" font-weight="600" fill="{INK}">{k + 1}</text>')
    out.append('</g>')
    return ''.join(out)

hero_left = (f'<svg class="art-hero l" viewBox="0 0 240 318" aria-hidden="true">{film_strip()}'
             f'{dash("M188 92 C 214 82, 232 70, 246 52", INK)}'
             f'{hand(118, 312, "the video", INK, 22)}</svg>')
hero_right = (f'<svg class="art-hero r" viewBox="0 0 240 300" aria-hidden="true">'
              f'{dash("M-6 52 C 14 66, 34 74, 62 78", INK)}{gram_doodle()}'
              f'{hand(140, 224, "frame × frame", INK, 18)}'
              f'{hand(140, 262, "its temporal structure", ORANGE, 22)}</svg>')

BLOCKS = {
    'hero': f'<div class="art-hero-wrap" aria-hidden="true">{hero_left}{hero_right}</div>',
}

if __name__ == '__main__':
    p = ROOT / 'index.html'
    s = p.read_text()
    for k, v in BLOCKS.items():
        s, n = re.subn(rf'<!--art:{k}-->.*?<!--/art:{k}-->', f'<!--art:{k}-->{v}<!--/art:{k}-->', s, flags=re.S)
        print(k, 'updated' if n else 'MARKER MISSING')
    p.write_text(s)
