"""
glyphs - the symbols that go on road signs, drawn as vectors.

Why draw them instead of collecting photographs: the training set has to
cover Indian, European and US signs, and there is no licensed image corpus
available to this build. Drawing them from the standards means every class
is available in unlimited quantity, perfectly labelled, and - the part that
actually matters - geometrically correct, so what the network learns is the
real distinguishing structure (a bent arrow versus a straight one, three
lamps versus two) rather than the compression noise of one photograph.

Everything is normalised: a glyph draws itself inside a box, in coordinates
0..1, with y increasing downward. That is what lets one pedestrian figure
serve an Indian triangle, a European triangle and a US diamond without being
redrawn three times.

Strokes are deliberately heavy. At the size a sign occupies in a dash-cam
frame - often 20 to 40 px - a thin line is one grey smear, and a glyph whose
identity lives in thin lines is not learnable. Real signs are drawn heavy for
exactly the same reason, so this is fidelity, not a shortcut.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------- fonts
_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]
_WIDE_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]
_DEVA_CANDIDATES = [
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/opentype/unifont/unifont.otf",
]


def _first(paths):
    import os
    for p in paths:
        if os.path.exists(p):
            return p
    return None


FONT_NARROW = _first(_FONT_CANDIDATES)
FONT_WIDE = _first(_WIDE_CANDIDATES)
FONT_DEVA = _first(_DEVA_CANDIDATES)
_CACHE = {}


def font(size, wide=False, deva=False):
    path = FONT_DEVA if deva else (FONT_WIDE if wide else FONT_NARROW)
    key = (path, int(size))
    if key not in _CACHE:
        _CACHE[key] = (ImageFont.truetype(path, int(size)) if path
                       else ImageFont.load_default())
    return _CACHE[key]


# --------------------------------------------------------------- pen
class Pen:
    """Draws normalised shapes into a pixel box of a BGR(A) canvas."""

    def __init__(self, img, box):
        self.img = img
        # A sign face is BGRA. cv2.fillPoly given a 3-tuple on a 4-channel
        # image writes alpha = 0, so every symbol drawn that way was punching
        # a TRANSPARENT HOLE in the plate instead of painting on it. Black
        # glyphs happened to look right against a dark preview and white ones
        # disappeared, which is how this survived a visual check. Every
        # colour now goes through _c().
        self.nch = img.shape[2] if img.ndim == 3 else 1
        self.x0, self.y0, self.x1, self.y1 = [float(v) for v in box]
        self.w = self.x1 - self.x0
        self.h = self.y1 - self.y0
        self.s = min(self.w, self.h)

    def _c(self, color):
        c = tuple(int(v) for v in color[:3])
        return (*c, 255) if self.nch == 4 else c

    # -- coordinate helpers
    def P(self, x, y):
        return (int(round(self.x0 + x * self.w)), int(round(self.y0 + y * self.h)))

    def Pf(self, x, y):
        return (self.x0 + x * self.w, self.y0 + y * self.h)

    def R(self, r):
        return max(1, int(round(r * self.s)))

    def LW(self, t):
        return max(1, int(round(t * self.s)))

    # -- primitives
    def poly(self, pts, color, fill=True, lw=0.04):
        a = np.array([self.P(x, y) for x, y in pts], np.int32)
        if fill:
            cv2.fillPoly(self.img, [a], self._c(color), cv2.LINE_AA)
        else:
            cv2.polylines(self.img, [a], True, self._c(color), self.LW(lw),
                          cv2.LINE_AA)

    def rect(self, x0, y0, x1, y1, color, fill=True, lw=0.04):
        self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], color, fill, lw)

    def line(self, p0, p1, color, lw=0.06, cap=True):
        cv2.line(self.img, self.P(*p0), self.P(*p1), self._c(color),
                 self.LW(lw), cv2.LINE_AA)
        if cap:
            r = max(1, self.LW(lw) // 2)
            cv2.circle(self.img, self.P(*p0), r, self._c(color), -1,
                       cv2.LINE_AA)
            cv2.circle(self.img, self.P(*p1), r, self._c(color), -1,
                       cv2.LINE_AA)

    def circle(self, cx, cy, r, color, fill=True, lw=0.05):
        cv2.circle(self.img, self.P(cx, cy), self.R(r), self._c(color),
                   -1 if fill else self.LW(lw), cv2.LINE_AA)

    def ellipse(self, cx, cy, rx, ry, color, fill=True, lw=0.05,
                a0=0, a1=360, rot=0):
        cv2.ellipse(self.img, self.P(cx, cy), (self.R(rx), self.R(ry)),
                    rot, a0, a1, self._c(color),
                    -1 if fill else self.LW(lw), cv2.LINE_AA)

    def text(self, s, cx, cy, h, color, wide=False, deva=False, squeeze=1.0,
             max_w=0.98):
        """Centred text whose cap height is `h` of the box. Rendered through
        PIL (OpenCV's Hershey faces look nothing like sign lettering) and
        composited, so it inherits the canvas's anti-aliasing."""
        if not s:
            return
        px = max(6, int(round(h * self.s * 1.38)))
        f = font(px, wide=wide, deva=deva)
        tmp = Image.new("L", (px * (len(s) + 2) + 24, int(px * 2.0) + 24), 0)
        d = ImageDraw.Draw(tmp)
        d.text((12, 12), s, font=f, fill=255)
        bb = tmp.getbbox()
        if bb is None:
            return
        g = np.array(tmp.crop(bb))
        if squeeze != 1.0:
            g = cv2.resize(g, (max(1, int(g.shape[1] * squeeze)), g.shape[0]),
                           interpolation=cv2.INTER_AREA)
        th = h * self.s
        sc = th / max(1, g.shape[0])
        gw, gh = max(1, int(g.shape[1] * sc)), max(1, int(round(th)))
        # Shrink to fit rather than overflow. A legend that runs off its own
        # plate ('WRONG WAY' as 'RONWA') is not a harder training example,
        # it is a wrong one - the network would learn a clipped word.
        lim = max_w * self.w
        if gw > lim:
            k = lim / gw
            gw, gh = max(1, int(gw * k)), max(1, int(gh * k))
        g = cv2.resize(g, (gw, gh), interpolation=cv2.INTER_AREA)
        cx_px, cy_px = self.Pf(cx, cy)
        x = int(round(cx_px - gw / 2)); y = int(round(cy_px - gh / 2))
        _blend_mask(self.img, g, x, y, color)


def _blend_mask(img, mask, x, y, color):
    """Alpha-composite a single-channel mask as a flat colour. Clipped to the
    canvas, because glyphs near a plate edge legitimately overhang."""
    H, W = img.shape[:2]
    h, w = mask.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    m = mask[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) / 255.0
    roi = img[y0:y1, x0:x1]
    nch = roi.shape[2] if roi.ndim == 3 else 1
    for c in range(min(3, nch)):
        roi[:, :, c] = (roi[:, :, c] * (1 - m) + color[c] * m).astype(roi.dtype)
    if nch == 4:
        roi[:, :, 3] = np.maximum(roi[:, :, 3], (m * 255).astype(roi.dtype))


# ===================================================================== #
#  ARROWS                                                               #
#  Built from filled rectangles plus a triangular head rather than one   #
#  polygon: the pieces overlap, they are the same colour, and the result #
#  is identical - but a bent arrow written as a single 10-vertex polygon #
#  is unreadable code and was wrong twice before this.                   #
# ===================================================================== #
def a_straight(pen, color, w=0.17, tip=0.09, base=0.33, tail=0.91, head=0.20):
    pen.rect(0.5 - w / 2, base, 0.5 + w / 2, tail, color)
    pen.poly([(0.5, tip), (0.5 - head, base + 0.02), (0.5 + head, base + 0.02)],
             color)


def a_bent(pen, color, side="left", w=0.17, arm=0.34, head=0.17):
    """Shaft up from the bottom, then a right-angle turn and a head. This is
    the Indian / Vienna 'compulsory turn' arrow."""
    sgn = -1.0 if side == "left" else 1.0
    pen.rect(0.5 - w / 2, arm - w / 2, 0.5 + w / 2, 0.90, color)
    xe = 0.5 + sgn * 0.26
    pen.rect(min(0.5 + w / 2, xe), arm - w / 2, max(0.5 - w / 2, xe),
             arm + w / 2, color)
    tip = 0.5 + sgn * 0.44
    pen.poly([(tip, arm), (xe, arm - head), (xe, arm + head)], color)


def a_diag(pen, color, side="left", w=0.17):
    """Diagonal arrow - 'keep left' / 'keep right'."""
    sgn = -1.0 if side == "left" else 1.0
    p0 = (0.5 - sgn * 0.26, 0.86)
    p1 = (0.5 + sgn * 0.20, 0.26)
    pen.line(p0, p1, color, lw=w)
    ang = np.arctan2(p1[1] - p0[1], (p1[0] - p0[0]))
    for d in (-0.62, 0.62):
        pen.line(p1, (p1[0] - 0.30 * np.cos(ang + d),
                      p1[1] - 0.30 * np.sin(ang + d)), color, lw=w)


def a_uturn(pen, color, side="left", w=0.15):
    """Up on one side, over the top, back down with a head. Drawn as a half
    ellipse plus two bars so the stroke width stays constant."""
    sgn = -1.0 if side == "left" else 1.0
    xr = 0.5 + sgn * 0.21
    xl = 0.5 - sgn * 0.21
    pen.rect(xr - w / 2, 0.36, xr + w / 2, 0.90, color)
    pen.ellipse(0.5, 0.36, 0.21, 0.19, color, fill=False, lw=w, a0=180, a1=360)
    pen.rect(xl - w / 2, 0.36, xl + w / 2, 0.60, color)
    pen.poly([(xl, 0.86), (xl - 0.17, 0.58), (xl + 0.17, 0.58)], color)


def a_fork(pen, color, side="left", w=0.14):
    """Ahead-or-turn: a straight head and a bent head off one shaft."""
    sgn = -1.0 if side == "left" else 1.0
    pen.rect(0.5 - w / 2, 0.30, 0.5 + w / 2, 0.92, color)
    pen.poly([(0.5, 0.08), (0.5 - 0.16, 0.30), (0.5 + 0.16, 0.30)], color)
    pen.rect(min(0.5, 0.5 + sgn * 0.30), 0.52 - w / 2,
             max(0.5, 0.5 + sgn * 0.30), 0.52 + w / 2, color)
    xe = 0.5 + sgn * 0.30
    pen.poly([(0.5 + sgn * 0.46, 0.52), (xe, 0.52 - 0.14), (xe, 0.52 + 0.14)],
             color)


def a_split(pen, color, w=0.13):
    pen.rect(0.5 - w / 2, 0.52, 0.5 + w / 2, 0.92, color)
    for sgn in (-1, 1):
        pen.line((0.5, 0.56), (0.5 + sgn * 0.26, 0.26), color, lw=w)
        pen.poly([(0.5 + sgn * 0.36, 0.14), (0.5 + sgn * 0.12, 0.26),
                  (0.5 + sgn * 0.34, 0.36)], color)


def a_two_way(pen, color, w=0.13):
    for sgn, x in ((-1, 0.33), (1, 0.67)):
        if sgn < 0:
            pen.rect(x - w / 2, 0.26, x + w / 2, 0.82, color)
            pen.poly([(x, 0.10), (x - 0.14, 0.30), (x + 0.14, 0.30)], color)
        else:
            pen.rect(x - w / 2, 0.18, x + w / 2, 0.74, color)
            pen.poly([(x, 0.90), (x - 0.14, 0.70), (x + 0.14, 0.70)], color)


def slash(pen, color, lw=0.13, side="down"):
    """The prohibition bar. Vienna draws it top-left to bottom-right."""
    if side == "down":
        pen.line((0.17, 0.17), (0.83, 0.83), color, lw=lw)
    else:
        pen.line((0.17, 0.83), (0.83, 0.17), color, lw=lw)


# ===================================================================== #
#  FIGURES                                                              #
# ===================================================================== #
def g_pedestrian(pen, color, stride=1.0, zebra=False):
    pen.circle(0.47, 0.17, 0.075, color)
    pen.poly([(0.40, 0.26), (0.56, 0.26), (0.58, 0.52), (0.44, 0.54)], color)
    pen.line((0.52, 0.30), (0.68, 0.44), color, lw=0.055)       # fwd arm
    pen.line((0.44, 0.30), (0.33, 0.47), color, lw=0.055)       # back arm
    pen.line((0.50, 0.50), (0.63, 0.80 if zebra else 0.84), color, lw=0.075)
    pen.line((0.47, 0.50), (0.33, 0.78 if zebra else 0.82), color, lw=0.075)
    pen.line((0.63, 0.80 if zebra else 0.84), (0.72, 0.80 if zebra else 0.84),
             color, lw=0.05)
    if zebra:
        for i, x in enumerate((0.12, 0.33, 0.54, 0.75)):
            pen.rect(x, 0.86, x + 0.13, 0.95, color)


def g_children(pen, color):
    # taller child leading, smaller behind - the Vienna / IRC composition
    pen.circle(0.62, 0.20, 0.072, color)
    pen.poly([(0.55, 0.28), (0.70, 0.28), (0.72, 0.52), (0.57, 0.54)], color)
    pen.line((0.66, 0.33), (0.80, 0.26), color, lw=0.05)
    pen.line((0.63, 0.50), (0.72, 0.84), color, lw=0.07)
    pen.line((0.60, 0.50), (0.50, 0.82), color, lw=0.07)
    pen.circle(0.31, 0.31, 0.062, color)
    pen.poly([(0.25, 0.38), (0.38, 0.38), (0.39, 0.58), (0.26, 0.60)], color)
    pen.line((0.27, 0.42), (0.17, 0.36), color, lw=0.045)
    pen.line((0.33, 0.57), (0.39, 0.85), color, lw=0.06)
    pen.line((0.30, 0.57), (0.22, 0.84), color, lw=0.06)


def g_worker(pen, color):
    pen.circle(0.40, 0.21, 0.072, color)
    pen.rect(0.31, 0.15, 0.49, 0.185, color)                    # hard hat brim
    pen.poly([(0.33, 0.29), (0.49, 0.29), (0.51, 0.56), (0.35, 0.58)], color)
    pen.line((0.46, 0.33), (0.66, 0.43), color, lw=0.05)
    pen.line((0.34, 0.33), (0.22, 0.46), color, lw=0.05)
    pen.line((0.42, 0.55), (0.50, 0.84), color, lw=0.07)
    pen.line((0.38, 0.55), (0.28, 0.83), color, lw=0.07)
    pen.line((0.22, 0.46), (0.74, 0.62), color, lw=0.04)        # shovel shaft
    pen.poly([(0.70, 0.56), (0.84, 0.62), (0.70, 0.70)], color)  # blade
    pen.poly([(0.56, 0.90), (0.96, 0.90), (0.80, 0.74)], color)  # spoil heap


def g_cycle(pen, color):
    pen.circle(0.25, 0.66, 0.175, color, fill=False, lw=0.045)
    pen.circle(0.75, 0.66, 0.175, color, fill=False, lw=0.045)
    pen.line((0.25, 0.66), (0.47, 0.66), color, lw=0.035)
    pen.line((0.47, 0.66), (0.40, 0.36), color, lw=0.035)
    pen.line((0.40, 0.36), (0.75, 0.66), color, lw=0.035)
    pen.line((0.47, 0.66), (0.62, 0.38), color, lw=0.035)
    pen.line((0.62, 0.38), (0.75, 0.66), color, lw=0.035)
    pen.line((0.33, 0.33), (0.47, 0.33), color, lw=0.035)       # bars
    pen.line((0.40, 0.36), (0.40, 0.31), color, lw=0.03)
    pen.line((0.58, 0.31), (0.68, 0.31), color, lw=0.04)        # saddle


def g_motorcycle(pen, color):
    pen.circle(0.24, 0.70, 0.155, color, fill=False, lw=0.06)
    pen.circle(0.76, 0.70, 0.155, color, fill=False, lw=0.06)
    pen.poly([(0.30, 0.62), (0.55, 0.50), (0.74, 0.56), (0.72, 0.68),
              (0.34, 0.70)], color)
    pen.line((0.33, 0.56), (0.28, 0.34), color, lw=0.045)
    pen.line((0.20, 0.31), (0.38, 0.31), color, lw=0.04)
    pen.poly([(0.52, 0.46), (0.68, 0.46), (0.66, 0.54), (0.50, 0.54)], color)


def g_car(pen, color, y=0.50, scale=1.0):
    """Side silhouette. Used by slippery-road, no-overtaking and as the
    'other vehicle' in overtaking signs."""
    def m(x, yy):
        return (0.5 + (x - 0.5) * scale, y + (yy - 0.5) * scale)
    pen.poly([m(0.10, 0.60), m(0.18, 0.60), m(0.26, 0.40), m(0.56, 0.38),
              m(0.70, 0.56), m(0.90, 0.58), m(0.92, 0.70), m(0.10, 0.70)],
             color)
    pen.circle(*m(0.28, 0.72), 0.075 * scale, color)
    pen.circle(*m(0.76, 0.72), 0.075 * scale, color)


def g_truck(pen, color):
    pen.poly([(0.06, 0.38), (0.52, 0.38), (0.52, 0.70), (0.06, 0.70)], color)
    pen.poly([(0.54, 0.48), (0.72, 0.48), (0.86, 0.58), (0.86, 0.70),
              (0.54, 0.70)], color)
    pen.circle(0.22, 0.74, 0.078, color)
    pen.circle(0.70, 0.74, 0.078, color)


def g_bus(pen, color, bg=(255, 255, 255)):
    pen.poly([(0.08, 0.28), (0.88, 0.28), (0.92, 0.68), (0.08, 0.68)], color)
    for i in range(4):                                   # windows
        pen.rect(0.13 + i * 0.175, 0.34, 0.26 + i * 0.175, 0.47, bg)
    pen.circle(0.26, 0.74, 0.082, color)
    pen.circle(0.74, 0.74, 0.082, color)


def g_cow(pen, color):
    pen.ellipse(0.55, 0.47, 0.30, 0.185, color)                 # body
    pen.ellipse(0.21, 0.37, 0.135, 0.105, color)                # head
    pen.poly([(0.11, 0.28), (0.05, 0.17), (0.17, 0.25)], color)  # horns
    pen.poly([(0.27, 0.27), (0.33, 0.16), (0.32, 0.28)], color)
    pen.poly([(0.30, 0.36), (0.40, 0.33), (0.40, 0.50), (0.30, 0.50)], color)
    for x in (0.34, 0.47, 0.66, 0.78):
        pen.line((x, 0.60), (x + 0.02, 0.88), color, lw=0.062)
    pen.line((0.84, 0.38), (0.93, 0.20), color, lw=0.032)       # tail
    pen.circle(0.94, 0.19, 0.042, color)


def g_train(pen, color):
    pen.poly([(0.18, 0.32), (0.62, 0.32), (0.62, 0.70), (0.18, 0.70)], color)
    pen.rect(0.26, 0.18, 0.40, 0.33, color)                     # chimney
    pen.poly([(0.62, 0.42), (0.84, 0.42), (0.84, 0.70), (0.62, 0.70)], color)
    pen.circle(0.30, 0.76, 0.080, color)
    pen.circle(0.54, 0.76, 0.062, color)
    pen.circle(0.74, 0.76, 0.062, color)
    pen.rect(0.10, 0.84, 0.92, 0.90, color)                     # track


def g_crossbuck(pen, color, lw=0.13):
    pen.line((0.12, 0.12), (0.88, 0.88), color, lw=lw)
    pen.line((0.88, 0.12), (0.12, 0.88), color, lw=lw)


def g_gate(pen, color, bg=(255, 255, 255)):
    """The level-crossing gate. The stripes must be painted in the PLATE's
    own colour, not white: on a white triangle a white stripe is invisible
    and the sign renders as a plain bar, which is a different sign."""
    pen.rect(0.10, 0.20, 0.17, 0.86, color)                     # post
    pen.rect(0.17, 0.36, 0.92, 0.48, color)                     # boom
    for i in range(3):
        pen.rect(0.265 + i * 0.215, 0.375, 0.355 + i * 0.215, 0.465, bg)


def g_traffic_signal(pen, color, lamps=(None, None, None)):
    """Three lamps in a housing. `lamps` lets a signal-ahead sign show real
    lamp colours, which is how both Vienna and MUTCD draw it."""
    pen.rect(0.29, 0.05, 0.71, 0.88, color)
    cols = lamps if any(lamps) else ((46, 46, 230), (28, 176, 240), (90, 210, 70))
    for i, c in enumerate(cols):
        pen.circle(0.50, 0.185 + i * 0.265, 0.125, c if c else (70, 70, 70))
    pen.rect(0.44, 0.88, 0.56, 0.98, color)


def g_horn(pen, color):
    pen.poly([(0.16, 0.42), (0.34, 0.42), (0.58, 0.24), (0.58, 0.76),
              (0.34, 0.58), (0.16, 0.58)], color)
    for i, r in enumerate((0.10, 0.17, 0.24)):
        pen.ellipse(0.62, 0.50, r, r, color, fill=False, lw=0.028,
                    a0=-55, a1=55)


def g_barrier(pen, color, bg=(255, 255, 255)):
    pen.rect(0.06, 0.40, 0.94, 0.56, color)
    for i in range(4):
        pen.poly([(0.115 + i * 0.22, 0.405), (0.195 + i * 0.22, 0.405),
                  (0.145 + i * 0.22, 0.555), (0.065 + i * 0.22, 0.555)], bg)
    pen.rect(0.14, 0.56, 0.22, 0.90, color)
    pen.rect(0.78, 0.56, 0.86, 0.90, color)


def g_cross_roads(pen, color, lw=0.15):
    pen.rect(0.5 - lw / 2, 0.06, 0.5 + lw / 2, 0.94, color)
    pen.rect(0.06, 0.5 - lw / 2, 0.94, 0.5 + lw / 2, color)


def g_side_road(pen, color, side="right", lw=0.15, stagger=False):
    pen.rect(0.5 - lw / 2, 0.06, 0.5 + lw / 2, 0.94, color)
    y = 0.42
    if side == "right":
        pen.rect(0.5, y - lw / 2, 0.92, y + lw / 2, color)
    else:
        pen.rect(0.08, y - lw / 2, 0.5, y + lw / 2, color)
    if stagger:
        y2 = 0.68
        if side == "right":
            pen.rect(0.08, y2 - lw / 2, 0.5, y2 + lw / 2, color)
        else:
            pen.rect(0.5, y2 - lw / 2, 0.92, y2 + lw / 2, color)


def g_t_junction(pen, color, lw=0.15):
    pen.rect(0.5 - lw / 2, 0.40, 0.5 + lw / 2, 0.94, color)
    pen.rect(0.06, 0.40 - lw / 2, 0.94, 0.40 + lw / 2, color)


def g_y_junction(pen, color, lw=0.14):
    pen.rect(0.5 - lw / 2, 0.52, 0.5 + lw / 2, 0.94, color)
    pen.line((0.5, 0.56), (0.16, 0.14), color, lw=lw)
    pen.line((0.5, 0.56), (0.84, 0.14), color, lw=lw)


def g_merge(pen, color, side="right", lw=0.14):
    pen.rect(0.5 - lw / 2, 0.20, 0.5 + lw / 2, 0.94, color)
    if side == "right":
        pen.line((0.5, 0.62), (0.86, 0.22), color, lw=lw)
    else:
        pen.line((0.5, 0.62), (0.14, 0.22), color, lw=lw)


def g_roundabout(pen, color):
    for i in range(3):
        a0 = -80 + i * 120
        pen.ellipse(0.5, 0.5, 0.30, 0.30, color, fill=False, lw=0.095,
                    a0=a0, a1=a0 + 78)
    for i in range(3):
        a = np.deg2rad(-80 + i * 120 + 78)
        cx, cy = 0.5 + 0.30 * np.cos(a), 0.5 + 0.30 * np.sin(a)
        t = a + np.pi / 2
        pen.poly([(cx + 0.13 * np.cos(t), cy + 0.13 * np.sin(t)),
                  (cx - 0.10 * np.cos(t) + 0.10 * np.cos(a),
                   cy - 0.10 * np.sin(t) + 0.10 * np.sin(a)),
                  (cx - 0.10 * np.cos(t) - 0.10 * np.cos(a),
                   cy - 0.10 * np.sin(t) - 0.10 * np.sin(a))], color)


def g_curve(pen, color, side="left", hairpin=False, double=False, lw=0.13):
    """A bend in the road, drawn as the road edge rather than an arrow - the
    Vienna/IRC convention."""
    sgn = -1.0 if side == "left" else 1.0
    if hairpin:
        pts = [(0.5 - sgn * 0.02, 0.94), (0.5 - sgn * 0.04, 0.58),
               (0.5 + sgn * 0.30, 0.40), (0.5 + sgn * 0.26, 0.18),
               (0.5 - sgn * 0.14, 0.10)]
    elif double:
        pts = [(0.5, 0.94), (0.5 + sgn * 0.22, 0.68), (0.5 - sgn * 0.18, 0.42),
               (0.5 + sgn * 0.12, 0.12)]
    else:
        pts = [(0.5 - sgn * 0.10, 0.94), (0.5 - sgn * 0.08, 0.60),
               (0.5 + sgn * 0.14, 0.34), (0.5 + sgn * 0.34, 0.14)]
    for a, b in zip(pts, pts[1:]):
        pen.line(a, b, color, lw=lw)


def g_narrow(pen, color, lw=0.10):
    pen.line((0.14, 0.94), (0.34, 0.18), color, lw=lw)
    pen.line((0.86, 0.94), (0.66, 0.18), color, lw=lw)


def g_narrow_bridge(pen, color, lw=0.11):
    pen.rect(0.10, 0.18, 0.24, 0.82, color)
    pen.rect(0.76, 0.18, 0.90, 0.82, color)
    pen.line((0.34, 0.94), (0.40, 0.14), color, lw=lw * 0.7)
    pen.line((0.66, 0.94), (0.60, 0.14), color, lw=lw * 0.7)


def g_hump(pen, color, dip=False, lw=0.10):
    pen.rect(0.06, 0.74, 0.94, 0.80, color)
    if dip:
        pen.ellipse(0.5, 0.62, 0.30, 0.22, color, fill=False, lw=lw,
                    a0=20, a1=160)
    else:
        pen.ellipse(0.5, 0.74, 0.30, 0.24, color, fill=False, lw=lw,
                    a0=200, a1=340)


def g_rough(pen, color, lw=0.08):
    pen.rect(0.06, 0.80, 0.94, 0.86, color)
    for i in range(3):
        pen.ellipse(0.26 + i * 0.24, 0.74, 0.11, 0.12, color, fill=False,
                    lw=lw, a0=195, a1=345)


def g_slippery(pen, color):
    g_car(pen, color, y=0.36, scale=0.78)
    for x in (0.30, 0.66):
        pen.ellipse(x, 0.70, 0.09, 0.07, color, fill=False, lw=0.05,
                    a0=160, a1=380)
        pen.ellipse(x + 0.08, 0.82, 0.09, 0.07, color, fill=False, lw=0.05,
                    a0=-20, a1=200)


def g_gravel(pen, color):
    pen.circle(0.34, 0.56, 0.19, color, fill=False, lw=0.07)
    pen.rect(0.06, 0.82, 0.94, 0.88, color)
    rng = np.random.default_rng(7)
    for _ in range(11):
        x = 0.52 + rng.random() * 0.42
        y = 0.28 + rng.random() * 0.44
        pen.circle(x, y, 0.022 + rng.random() * 0.018, color)


def g_rocks(pen, color):
    pen.poly([(0.12, 0.92), (0.12, 0.20), (0.46, 0.92)], color)   # cliff
    pen.poly([(0.56, 0.34), (0.70, 0.28), (0.74, 0.44), (0.58, 0.48)], color)
    pen.poly([(0.74, 0.56), (0.88, 0.54), (0.90, 0.70), (0.76, 0.72)], color)
    pen.poly([(0.54, 0.72), (0.66, 0.70), (0.68, 0.84), (0.56, 0.86)], color)


def g_steep(pen, color, down=False, pct="10%", bg=(255, 255, 255)):
    """The number sits ON the filled wedge, so it is painted in the plate
    colour showing through, not in white - on a yellow US diamond a white
    numeral washes out completely."""
    if down:
        pen.poly([(0.08, 0.24), (0.94, 0.80), (0.08, 0.80)], color)
        pen.text(pct, 0.40, 0.655, 0.165, bg)
    else:
        pen.poly([(0.92, 0.24), (0.92, 0.80), (0.06, 0.80)], color)
        pen.text(pct, 0.62, 0.655, 0.165, bg)


def g_gap_median(pen, color, lw=0.10):
    pen.rect(0.20, 0.06, 0.20 + lw, 0.38, color)
    pen.rect(0.20, 0.62, 0.20 + lw, 0.94, color)
    pen.rect(0.70, 0.06, 0.70 + lw, 0.38, color)
    pen.rect(0.70, 0.62, 0.70 + lw, 0.94, color)
    pen.line((0.32, 0.50), (0.66, 0.50), color, lw=0.07)
    pen.poly([(0.74, 0.50), (0.62, 0.40), (0.62, 0.60)], color)


def g_pedestrian_subway(pen, color):
    pen.ellipse(0.5, 0.80, 0.40, 0.36, color, fill=False, lw=0.09,
                a0=180, a1=360)
    g_pedestrian(pen, color)


def g_first_aid(pen, color, lw=0.20):
    pen.rect(0.5 - lw / 2, 0.16, 0.5 + lw / 2, 0.84, color)
    pen.rect(0.16, 0.5 - lw / 2, 0.84, 0.5 + lw / 2, color)


def g_fuel(pen, color):
    pen.poly([(0.26, 0.18), (0.62, 0.18), (0.62, 0.88), (0.26, 0.88)], color)
    pen.rect(0.32, 0.26, 0.56, 0.44, (250, 250, 250))
    pen.line((0.62, 0.30), (0.78, 0.30), color, lw=0.05)
    pen.line((0.78, 0.30), (0.78, 0.62), color, lw=0.05)
    pen.rect(0.20, 0.88, 0.70, 0.94, color)


def g_weight(pen, color, text="7.5t"):
    pen.text(text, 0.5, 0.5, 0.40, color, squeeze=0.92)


def g_height(pen, color, text="4.5m"):
    pen.line((0.18, 0.16), (0.82, 0.16), color, lw=0.07)
    pen.line((0.18, 0.84), (0.82, 0.84), color, lw=0.07)
    pen.text(text, 0.5, 0.50, 0.30, color, squeeze=0.92)
    pen.poly([(0.5, 0.22), (0.44, 0.32), (0.56, 0.32)], color)
    pen.poly([(0.5, 0.78), (0.44, 0.68), (0.56, 0.68)], color)


def g_letter(pen, color, ch="P", h=0.62):
    pen.text(ch, 0.5, 0.5, h, color)
