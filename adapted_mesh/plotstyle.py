"""Style of the figures.

Colours have a fixed meaning.  Blue: the explicit map f_L, certified quantities, family (A).  Orange: the Lorenz flow and its simulations, actual
errors and values, family (B).  Red, purple and turquoise: special curves.  If a panel has one curve for every value of an index or of alpha, the
colours run from cold to warm with that value; the legend lists all values with their colours, and the value also stands at its curve.  A line joins
the computed values; the pale band behind it, in a tint of the same colour, is the prediction or the curve with which it is compared.  Gray lines are
for reference.  There are no symbols on the curves.  Values with a standard error are drawn as error bars, histograms as steps, and the slope of a
line in logarithmic scales is shown by a small triangle in the colour of that line.

The legend stands above the frame and covers no part of the graph.  Its samples look exactly like the curves: a sample for curves in several colours
shows all these colours.  An arrow has the colour of the curve that it names, ends on this curve (function note, argument on) and crosses no other
curve.  With --test the distance of every arrow head from its curve, and from the nearest other curve, is measured on the finished panel.

Every panel is a file of its own, at the size at which it is printed: boxed frame, ticks inside, Computer Modern type set by LaTeX."""
import matplotlib; matplotlib.use('agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Polygon, Patch
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex
from matplotlib.ticker import FixedLocator, NullFormatter, LogLocator, MultipleLocator, FuncFormatter, AutoMinorLocator, NullLocator

BLUE, ORANGE, RED = '#1F7FD4', '#F0701A', '#DB3049'
TEAL, GREEN, GOLD, PURPLE = '#12A3AF', '#45A638', '#E2A100', '#9A52C7'
SCALE = [BLUE, TEAL, GREEN, GOLD, ORANGE, RED]                               # from cold to warm
INK, GRAY, SOFT = '#222222', '#7A7A7A', '#C4C4C4'                             # neutral texts and triangles; reference lines; faint lines
DASH, SHORT, DOT = (0, (4.0, 2.2)), (0, (2.4, 1.3)), (0, (1, 1.5))           # in units of the line width
MAIN, WIDE = 1.7, 5.0                                                        # widths of a curve and of the band behind it (pt)


def mix(c, d, w): return '#' + ''.join('%02X' % round(int(c[i:i + 2], 16) * w + int(d[i:i + 2], 16) * (1 - w)) for i in (1, 3, 5))
def tint(c, w=0.36): return mix(c, '#FFFFFF', w)                              # pale tone of a colour, for bands and areas
def scale(n): return {5: SCALE[:5], 6: SCALE}[n]


def contrast(c):
    """contrast of a colour on white"""
    v = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]; v = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
    return 1.05 / (0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2] + 0.05)


def deep(c, k=4.7):
    """tone of a colour for texts: its contrast on white is at least k"""
    w = 1.0
    while contrast(mix(c, '#000000', w)) < k: w -= 0.01
    return mix(c, '#000000', w)


RC = {'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False, 'pgf.preamble': r'\usepackage{amsmath,amssymb}', 'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
      'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False, 'font.size': 10, 'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
      'axes.linewidth': 0.8, 'axes.edgecolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'xtick.labelcolor': 'black', 'ytick.labelcolor': 'black',
      'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.size': 4.4, 'ytick.major.size': 4.4,
      'xtick.minor.size': 2.3, 'ytick.minor.size': 2.3, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
      'lines.linewidth': MAIN, 'lines.solid_capstyle': 'round', 'axes.spines.top': True, 'axes.spines.right': True, 'axes.grid': False,
      'savefig.bbox': None, 'pdf.fonttype': 42, 'xtick.major.pad': 4.2, 'ytick.major.pad': 3.4, 'axes.labelpad': 1.6, 'figure.max_open_warning': 0}
LEG, ROW, NOTE = 10.0, 0.182, 10.0                                         # size of the legend type (pt), height of a row (in), size of the notes (pt)


def panel(w=2.94, h=2.62, left=0.62, right=0.12, bottom=0.46, rows=1):
    """one panel with room for a legend of the given number of rows; h is the height without the legend"""
    top = 0.09 + rows * ROW; H = h - 0.13 + top; plt.rcParams.update(RC); fig = plt.figure(figsize=(w, H))
    ax = fig.add_axes([left / w, bottom / H, (w - left - right) / w, (H - bottom - top) / H]); return fig, ax


# ---- curves (the colour of a band is kept in its gid)
def main(c=BLUE, lw=MAIN, z=3.0, ls='-', **k): return dict(color=c, lw=lw, ls=ls, zorder=z, solid_joinstyle='round', solid_capstyle='round', dash_capstyle='butt', **k)
def back(c=BLUE, lw=WIDE, z=1.6, **k): return dict(color=tint(c), gid=c, lw=lw, ls='-', zorder=z, solid_joinstyle='round', solid_capstyle='butt', **k)      # wide pale band behind a curve
def refer(ls=DASH, lw=1.2, c=GRAY, z=1.4, **k): return dict(color=c, lw=lw, ls=ls, zorder=z, dash_capstyle='butt', **k)                         # reference line


def errors(ax, x, v, w, c=ORANGE, cap=3.4, lw=1.4, z=4.0):
    """values with one standard error: a bar with caps, and a short horizontal stroke at the value; returns the bars"""
    B = ax.vlines(x, v - w, v + w, color=c, lw=lw, zorder=z); s = dict(color=c, ls='', marker='_', zorder=z)
    ax.plot(x, v, **s, ms=2 * cap + 3.0, mew=min(lw + 0.8, 1.6 * lw)); ax.plot(x, v - w, **s, ms=2 * cap, mew=lw); ax.plot(x, v + w, **s, ms=2 * cap, mew=lw); return B


def histogram(ax, v, b, c=ORANGE):
    """histogram with the edges b: steps over a pale ground"""
    ax.stairs(v, b, fill=True, color=tint(c, 0.24), zorder=1); ax.stairs(v, b, color=c, lw=0.8, zorder=1.2)


def pieces(x, y, gap, u, v):
    """the points in order of x; the line is interrupted where two neighbours are further apart than gap; a point without neighbours is a short stroke in the direction of the curve (u, v)"""
    o = np.argsort(x); X, Y = [], []; w = 2.5e-3; i = np.argsort(u); u, v = np.asarray(u)[i], np.asarray(v)[i]
    for q in np.split(o, np.nonzero(np.diff(np.asarray(x)[o]) > gap)[0] + 1):
        a, b = np.asarray(x)[q], np.asarray(y)[q]
        if len(q) == 1: s = np.interp(a + w, u, v) - np.interp(a - w, u, v); a, b = np.r_[a - w, a, a + w], np.r_[b - s / 2, b, b + s / 2]
        X += [*a, np.nan]; Y += [*b, np.nan]
    return np.array(X[:-1]), np.array(Y[:-1])


# ---- notes: a text inside the frame, with an arrow to the curve or point that it names
def pixels(ax, xy):
    with np.errstate(all='ignore'): return ax.transData.transform(np.asarray(xy, float))


def shape(q):
    """a curve, a set of strokes or bars, or an area of a panel: its polygons in pixels, half its line width in points, its colour, and whether its points are joined"""
    ax = q.axes; k = ax.figure.dpi / 72
    if isinstance(q, LineCollection): return [pixels(ax, s) for s in q.get_segments()], q.get_linewidth()[0] / 2, to_hex(q.get_color()[0]), True
    if isinstance(q, Patch): return [q.get_transform().transform(q.get_path().vertices)], 0.0, q.get_gid() or to_hex(q.get_edgecolor()), True
    P = pixels(ax, q.get_xydata()); c = q.get_gid() or to_hex(q.get_color()); m = q.get_marker(); s = q.get_markersize() * k; w = q.get_markeredgewidth() / 2
    if q.get_linestyle() not in ('', ' ', 'None', 'none'): return [P], q.get_linewidth() / 2, c, True
    ends = {2: ((0, 0), (0, s)), 3: ((0, 0), (0, -s)), '|': ((0, -s / 2), (0, s / 2)), '_': ((-s / 2, 0), (s / 2, 0))}.get(m)
    if ends: return [np.array([p + np.array(ends[0]), p + np.array(ends[1])]) for p in P], w, c, True
    return [P], q.get_markersize() / 2, to_hex(q.get_markerfacecolor()), False


def nearest(Ps, z, join=True):
    """the point of the polygons that is nearest to z"""
    best, D = None, np.inf
    for P in Ps:
        ok = np.isfinite(P).all(1)
        if not join or len(P) < 2: Q = P[ok]
        else: g = ok[:-1] & ok[1:]; a, b = P[:-1][g], P[1:][g]; d = b - a; n = (d ** 2).sum(1); w = np.clip(((z - a) * d).sum(1) / np.where(n > 0, n, 1), 0, 1); Q = a + w[:, None] * d
        if len(Q):
            r = np.hypot(*(Q - z).T); i = int(np.argmin(r))
            if r[i] < D: best, D = Q[i], r[i]
    return best


def onto(q, xy):
    """the point of the curve q that is nearest to xy, or that has the abscissa xy if this is a number (in pixels)"""
    Ps, w, c, join = shape(q); ax = q.axes
    if np.ndim(xy): return nearest(Ps, pixels(ax, xy), join)
    X = pixels(ax, (xy, ax.get_ylim()[1]))[0]
    for P in Ps:
        ok = np.isfinite(P).all(1)
        for i in np.nonzero(ok[:-1] & ok[1:] & (np.minimum(P[:-1, 0], P[1:, 0]) <= X) & (X <= np.maximum(P[:-1, 0], P[1:, 0])))[0]: a, b = P[i], P[i + 1]; return a + (X - a[0]) / (b[0] - a[0] if b[0] != a[0] else 1) * (b - a)
    raise ValueError('no point with abscissa %g' % xy)


def note(ax, t, xy, at, on=None, ha='center', va='center', rad=0.0, tc='axes fraction', start=1.4, size=NOTE, gap=None, head='-|>', lw=1.0, ground=False, c=None, **k):
    """text at the point `at` (fractions of the frame) with an arrow to the curve `on` of the panel.  The arrow ends at the edge of the curve (a little
    inside the edge of a band), at its point nearest to `xy`, or at its point with the abscissa `xy`.  If `on` is a colour, the arrow ends at the
    point `xy` itself.  The arrow has the colour of the curve (or the colour c), the text a readable tone of it.  The axes must have their final limits."""
    if on is None or isinstance(on, str): c, p, gap = c or on or INK, xy, gap or 0.0
    else: Ps, w, c1, join = shape(on); c = c or c1; p = tuple(ax.transData.inverted().transform(onto(on, xy))); gap = max(w - (2.2 if on.get_gid() and join and w > 2 else 0.1), 0) if gap is None else gap
    d = deep(c); s = ',head_length=0.46,head_width=0.19'
    if ground: k['bbox'] = dict(boxstyle='square,pad=0.08', facecolor='white', edgecolor='none')
    a = ax.annotate(t, xy=p, xycoords='data', xytext=at, textcoords=tc, ha=ha, va=va, fontsize=size, color=d, zorder=9, linespacing=1.08,
                    arrowprops=dict(arrowstyle=head + s, mutation_scale=11.0, lw=lw, color=c, shrinkA=start, shrinkB=gap, connectionstyle='arc3,rad=%g' % rad, joinstyle='miter'), **k)
    a.aim = None if on is None or isinstance(on, str) else on; return a


def more(ax, xy, at, on=None, **k): return note(ax, '', xy, at, on, **{'start': 0, **k})     # a further arrow that starts at the point `at`
def text(ax, t, at, ha='center', va='center', size=NOTE, c=None, tc=None, **k): return ax.text(at[0], at[1], t, transform=tc or ax.transAxes, ha=ha, va=va, fontsize=size, color=deep(c) if c else INK, zorder=9, linespacing=1.08, **k)
def tag(ax, t, xy, d, ha='left', va='center', size=NOTE, c=None, **k): return ax.annotate(t, xy, xytext=d, textcoords='offset points', ha=ha, va=va, fontsize=size, zorder=9, color=deep(c) if c else INK, **k)      # label at a curve


def triangle(ax, p, x1, slope, one='$1$', rise='', below=True, log=True, pad=2.6, c=INK):
    """slope triangle: the long side runs from p to the abscissa x1 with the given slope; the right angle lies below it (or above it)"""
    x0, y0 = p; y1 = y0 * (x1 / x0) ** slope if log else y0 + slope * (x1 - x0); up = y1 > y0
    R = (x1, y0) if below == up else (x0, y1); ax.add_patch(Polygon([(x0, y0), (x1, y1), R], closed=True, fill=False, edgecolor=c, lw=1.0, zorder=2.4, joinstyle='miter'))
    xm = (x0 * x1) ** 0.5 if log else (x0 + x1) / 2; ym = (y0 * y1) ** 0.5 if log else (y0 + y1) / 2; bottom = R[1] == min(y0, y1); right = R[0] == max(x0, x1)
    tag(ax, one, (xm, R[1]), (0, -pad if bottom else pad), 'center', 'top' if bottom else 'bottom', c=c); tag(ax, rise, (R[0], ym), (pad + 0.8 if right else -pad - 0.8, 0), 'left' if right else 'right', 'center', c=c)


# ---- legends: an entry is a text with the description of its sample (none for a text alone); a row is a list of entries; a colour may be a list of colours
def line(t, c=BLUE, ls='-', lw=MAIN, **k): return t, dict(color=c, ls=ls, lw=lw, **k)
def wide(t, c=BLUE, **k): return t, dict(color=c, band=True, **k)
def both(t, c=BLUE, **k): return t, dict(color=c, band=True, ls='-', lw=MAIN, **k)
def dash(t, c=GRAY, ls=DASH, lw=1.2, **k): return t, dict(color=c, ls=ls, lw=lw, **k)
def area(t, c=ORANGE, edge=True): return t, dict(color=c, area=tint(c, 0.24), edge=c if edge else 'none')
def tick(t, c=BLUE): return t, dict(color=c, tick=True)
def bar(t, c=ORANGE): return t, dict(color=c, bar=True)
def cp(c=BLUE): return [line('computed', c), wide('predicted', c)]
def values(name, v, c, k=both, long=9.0): return [(name, None)] + [k('$%s$' % a, q, long=long) for a, q in zip(v, c)]          # the row "n = 1, 5, 10" with one sample for every value


def width(t, size=LEG):
    """width of a text set by LaTeX, in points"""
    from matplotlib.backends.backend_pgf import LatexManager
    from matplotlib.font_manager import FontProperties
    return LatexManager._get_cached_or_new().get_width_height_descent(t, FontProperties(size=size))[0]


def legend(ax, *rows, x=None, gap=3.6, sep=12.0, long=18.0, columns=False):
    """Draws the rows above the frame, centred over it (or at the abscissa x, in inches).  With columns the entries of the rows stand below each other."""
    fig = ax.figure; W, H = fig.get_size_inches() * 72; p = ax.get_position(); X = 72 * x if x else W * (p.x0 + p.x1) / 2; Y = H * p.y1 + 5.4; T = fig.dpi_scale_trans
    size = lambda d: 0.0 if d is None else d.get('long') or (6.4 if d.get('tick') or d.get('bar') else long)
    HW = [[size(d) for t, d in r] for r in rows]; TW = [[width(t) for t, d in r] for r in rows]
    if columns: HW = [[max(q) for q in zip(*HW)]] * len(rows); TW = [[max(q) for q in zip(*TW)]] * len(rows)
    def art(xs, y, c, lw, ls='-'): fig.add_artist(Line2D(np.array(xs) / 72, np.array([y, y]) / 72, transform=T, color=c, lw=lw, ls=ls, solid_capstyle='butt', dash_capstyle='butt'))
    def up(x, y0, y1, c, lw): fig.add_artist(Line2D(np.array([x, x]) / 72, np.array([y0, y1]) / 72, transform=T, color=c, lw=lw, solid_capstyle='butt'))
    for i, r in enumerate(rows):
        s = sep; after = lambda k, s: 0.0 if k == len(r) - 1 else 3.5 if r[k][1] is None else s
        tot = lambda s: sum(HW[i][k] + (gap if r[k][1] else 0) + TW[i][k] + after(k, s) for k in range(len(r)))
        while tot(s) > W - 3 and s > 5.0: s -= 0.25                           # a long row is set a little tighter
        u = min(max(X - tot(s) / 2, 1.5), W - 1.5 - tot(s)); v = Y + 72 * ROW * (len(rows) - 1 - i)
        if tot(s) > W - 3: print('legend too wide by %.1f pt:' % (tot(s) - W + 3), [t for t, d in r])
        for k, (t, d) in enumerate(r):
            hw, tw = HW[i][k], TW[i][k]
            if d:
                w = size(d); c = u + hw / 2; a = c - w / 2; m = v + 3.2; C = d['color'] if isinstance(d['color'], (list, tuple)) else [d['color']]; n = len(C); e = [(a + w * j / n, a + w * (j + 1) / n) for j in range(n)]
                if d.get('area'): fig.add_artist(Rectangle((a / 72, (m - 3.4) / 72), w / 72, 6.8 / 72, transform=T, facecolor=d['area'], edgecolor=d['edge'], lw=0.8))
                if d.get('band'): [art(q, m, tint(z), WIDE) for q, z in zip(e, C)]
                if d.get('ls'):
                    if n == 1: art(e[0], m, C[0], d['lw'], d['ls'])
                    elif d['ls'] == '-': [art(q, m, z, d['lw']) for q, z in zip(e, C)]
                    else: g = 1.6; l = (w + g) / n - g; [art((a + j * (l + g), a + j * (l + g) + l), m, z, d['lw']) for j, z in enumerate(C)]          # one dash of every colour
                if d.get('tick'): up(c, m - 4.4, m + 4.4, C[0], 1.8)
                if d.get('bar'): up(c, m - 4.4, m + 4.4, C[0], 1.4); [art((c - q, c + q), m + h, C[0], l) for h, q, l in ((-4.4, 3.2, 1.3), (0, 4.2, 1.9), (4.4, 3.2, 1.3))]
                u += hw + gap
            fig.text(u / W, v / H, t, fontsize=LEG, ha='left', va='baseline', color='black'); u += tw + after(k, s)


# ---- axes
def logticks(axis, ex, minor=True):
    axis.set_major_locator(FixedLocator([10.0 ** e for e in ex])); axis.set_minor_formatter(NullFormatter())
    axis.set_major_formatter(FuncFormatter(lambda v, p: r'$10^{%d}$' % round(np.log10(v)) if v > 0 else ''))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=60) if minor else LogLocator(base=10, subs=(1.0,), numticks=60))


def ticks(axis, vals, fmt='%g', minor=None):
    axis.set_major_locator(FixedLocator(vals)); axis.set_major_formatter(FuncFormatter(lambda v, p: '$' + (fmt % v if abs(v) > 1e-14 else fmt % 0) + '$')); axis.set_minor_formatter(NullFormatter())
    axis.set_minor_locator(MultipleLocator(minor) if minor else NullLocator())


def save(fig, name): fig.savefig(name, backend='pgf')


# ---- test of the layout: python3 make_... --test prints every text or arrow that touches a curve, the frame or another text, and measures the arrows
AIMS = []                                                                    # one row for every arrow: panel, text, curve, distances in points


def inspect(fig, name, tip=9.0):
    from matplotlib.backends.backend_pgf import FigureCanvasPgf
    from matplotlib.text import Annotation
    ax = fig.axes[0]; k = fig.dpi / 72; out = []; old = fig.canvas; r = FigureCanvasPgf(fig).get_renderer(); fig.canvas = old
    b = ax.get_tightbbox(r); W, H = fig.bbox.width, fig.bbox.height                # labels of the axes that leave the panel
    if b.x0 < 0.5 * k or b.y0 < 0.5 * k or b.x1 > W - 0.5 * k: out.append('edge     | left %.1f, right %.1f, bottom %.1f pt' % (b.x0 / k, (W - b.x1) / k, b.y0 / k))
    fr = ax.get_window_extent(r); C = []                                      # the curves, bars and triangles of the panel: polygons in pixels, joined or not, half width, colour, object
    for q in [*ax.lines, *[c for c in ax.collections if isinstance(c, LineCollection)]]: Ps, w, c, join = shape(q); C.append((Ps, join, w * k, c, q))
    for p in ax.patches:
        if isinstance(p, Polygon) and not p.get_fill(): Ps, w, c, join = shape(p); C.append((Ps, True, 0.6 * k, c, p))
    def seg(P):                                                               # points on the polygon P at a distance of at most one pixel
        P = P[np.isfinite(P).all(1)]
        if len(P) < 2: return P
        d = np.hypot(*np.diff(P, axis=0).T); n = np.minimum(np.maximum(1, d.astype(int)), 4000); return np.concatenate([P[i] + np.linspace(0, 1, n[i], endpoint=False)[:, None] * (P[i + 1] - P[i]) for i in range(len(d))] + [P[-1:]])
    D = []
    for Ps, on, m, c, q in C:
        P = np.concatenate([seg(P) if on else P[np.isfinite(P).all(1)] for P in Ps]); D.append((P[(P[:, 0] > fr.x0 - 1) & (P[:, 0] < fr.x1 + 1) & (P[:, 1] > fr.y0 - 1) & (P[:, 1] < fr.y1 + 1)], m, q))
    number = lambda q: 'line %d' % list(ax.lines).index(q) if q in list(ax.lines) else type(q).__name__
    T = [t for t in ax.texts]; B = {}
    for t in T:
        if isinstance(t, Annotation): t.update_positions(r)
        if t.get_text(): B[t] = matplotlib.text.Text.get_window_extent(t, r)
    for t, b in B.items():
        s = t.get_text().replace('\n', ' '); e = 1.0 * k
        if t.get_transform() == ax.transAxes or isinstance(t, Annotation):
            if b.x0 < fr.x0 + 2 * k or b.x1 > fr.x1 - 2 * k or b.y0 < fr.y0 + 2 * k or b.y1 > fr.y1 - 2 * k: out.append('frame    | %s | left %.1f right %.1f bottom %.1f top %.1f' % (s, (b.x0 - fr.x0) / k, (fr.x1 - b.x1) / k, (b.y0 - fr.y0) / k, (fr.y1 - b.y1) / k))
        for P, m, q in D:
            g = e + m; n = ((P[:, 0] > b.x0 - g) & (P[:, 0] < b.x1 + g) & (P[:, 1] > b.y0 - g) & (P[:, 1] < b.y1 + g)).sum()
            if n: out.append('on data  | %s | %d points of %s' % (s, n, number(q)))
        for u, c in B.items():
            if u is not t and id(u) > id(t) and b.x0 < c.x1 and c.x0 < b.x1 and b.y0 < c.y1 and c.y0 < b.y1: out.append('on text  | %s | %s' % (s, u.get_text().replace('\n', ' ')))
    for t in T:
        if not isinstance(t, Annotation) or t.arrow_patch is None: continue
        t.update_positions(r); p = t.arrow_patch._get_path_in_displaycoord()[0]; p = p[0] if isinstance(p, (list, tuple)) else p; V = p.interpolated(200).vertices if len(p.vertices) == 2 else p.to_polygons(closed_only=False)[0]; V = seg(np.asarray(V)); s = t.get_text().replace('\n', ' ') or '(arrow from %.2f, %.2f)' % tuple(t.xyann)
        L = np.hypot(*(V[-1] - V[0])) / k; E = V[-1]                          # E: the point of the arrow head
        if L > 66: out.append('long     | %s | %.0f pt' % (s, L))
        if L < 10: out.append('short    | %s | %.0f pt' % (s, L))
        a = getattr(t, 'aim', None)
        if a is None: AIMS.append((name, s, 'a point', 0.0, np.nan, '')) if t.arrowprops else None
        else:                                                                 # distance of the point from the edge of the named curve, and from the edge of the nearest curve of another colour
            Ps, w, c, join = shape(a); d0 = np.hypot(*(nearest(Ps, E, join) - E)) / k - w; R = []
            for Pq, on, m, cq, q in C:
                if q is a or cq.lower() == c.lower(): continue
                z = nearest(Pq, E, on)
                if z is not None: R.append((np.hypot(*(z - E)) / k - m / k, number(q)))
            d1, n1 = min(R) if R else (np.inf, '-'); AIMS.append((name, s, number(a), round(float(d0), 2), round(float(d1), 1), n1))
            if d0 > 0.4: out.append('AIM      | %s | ends %.1f pt from %s' % (s, d0, number(a)))
            if d1 < 2.0: out.append('AIM TWO  | %s | also %.1f pt from %s' % (s, d1, n1))
        W = V[np.hypot(*(V - E).T) > tip * k]
        for P, m, q in D:
            if not len(P) or not len(W): continue
            d = min(np.hypot(P[:, 0] - w[0], P[:, 1] - w[1]).min() for w in W[::2]); g = m + 0.9 * k
            if d < g: out.append('crosses  | %s | %s' % (s, number(q)))
        for u, c in B.items():
            if u is not t and ((V[:, 0] > c.x0) & (V[:, 0] < c.x1) & (V[:, 1] > c.y0) & (V[:, 1] < c.y1)).any(): out.append('on text  | arrow of %s | %s' % (s, u.get_text().replace('\n', ' ')))
    for o in out: print('   %-12s %s' % (name, o))
    return out


def aims():
    """prints the measurements of all arrows"""
    for n, s, c, d0, d1, o in AIMS: print('arrow | %s | %s | %s | %.2f | %.1f | %s' % (n, s, c, d0, d1, o))
    M = [a for a in AIMS if a[2] != 'a point']; print('%d arrows, %d of them to curves; largest distance from the named curve %.2f pt, smallest distance from another curve %.1f pt' % (len(AIMS), len(M), max(a[3] for a in M), min(a[4] for a in M)) if M else '')


# ---- notes of the panels that appear in both papers
def MAP(ax, left, right, diagonal):
    """the map f_L with its diagonal"""
    note(ax, 'left branch', -0.165, (0.215, 0.80), left); note(ax, 'right branch', 0.165, (0.780, 0.32), right)
    note(ax, 'diagonal', 0.27, (0.650, 0.92), diagonal); note(ax, 'infinite slope\nat $s=0$', (0.0, -0.78), (0.785, 0.11), right)


def FIT(ax, band, other):
    """the deviation of the fitted map from the computed one"""
    s, v = band.get_data(); k = int(np.argmax(np.abs(v))); note(ax, r'largest deviation $3.12\cdot10^{-7}$ at $s=0.193$', (s[k], v[k]), (0.60, (v[k] + 4) / 8), band)
    note(ax, 'the points not used in the fit lie on the same curve', (0.553, -0.36), (0.60, 0.13), other)


def SECTION(ax, cross, zero, leaf, T, curve, E, N):
    """the plane z = 27: the crossings, the leaf with coordinate zero, another leaf, and the ends of the transversal"""
    note(ax, 'crossings\nof the orbit', (-2.3, 2.45), (0.125, 0.705), cross); note(ax, 'crossings\nof the orbit', (2.3, -2.45), (0.875, 0.295), cross)
    x, y = zero.get_data(); i = int(np.argmin(x)); note(ax, curve, (x[i], y[i]), (0.092, 0.622), zero); x, y = leaf.get_data(); i = int(np.argmax(x)); note(ax, 'stable leaf', (x[i], y[i]), (0.895, 0.400), leaf)
    x, y = T.get_data(); i = int(np.argmin(x)); e = np.array((x[i], y[i])); d = -e / np.hypot(*e); n = np.array((-d[1], d[0]))          # d: direction of the transversal, n: normal
    ax.add_collection(LineCollection([[q - 0.42 * n, q + 0.42 * n] for q in (e, -e)], colors=[PURPLE], linewidths=[1.7], zorder=3.2))          # end strokes
    put = lambda t, x, y: ax.text(x, y, t, ha='center', va='center', fontsize=NOTE + 0.5, zorder=9, color=deep(PURPLE)); put(E, e[0] - 0.95, e[1] - 0.15); put('$-$' + E, -e[0] + 1.15, -e[1] - 0.95); put(N, 0.5 * -e[0] - 0.95, 0.5 * -e[1] + 0.40)
