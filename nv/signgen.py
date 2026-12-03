"""
signgen - renders a road sign face, to standard, as RGBA.

The problem this solves: the previous build trained on 59 textures pulled out
of a game's archives plus 22 Indian faces, and that folder is not in the
project any more, so the model could not even be refitted. More importantly,
a texture ripped from GTA V is a picture of an American sign drawn by an
artist, and the thing this has to read now is a real Indian road through a
real dash cam. Neither problem is fixed by finding more pictures.

So the faces are drawn here from the standards instead:

    India    IRC:67 / MoRTH - mandatory signs are a blue disc, cautionary a
             white or amber triangle with a red border, prohibitory a white
             disc inside a red ring.
    Europe   Vienna Convention - the same three families, slightly different
             red, and warning triangles that are usually pure white.
    USA      MUTCD - no red triangles at all: warnings are a yellow diamond,
             regulatory signs a white rectangle with black legend, and a
             speed limit is the words SPEED LIMIT above a numeral rather
             than a numeral in a red ring.

One CLASS means one MEANING, across all three. 'give_way' covers the Indian
and European inverted triangle and the American YIELD; the network is asked
what the sign means, not which country printed it. Which country it looks
like is a separate output head, because that is genuinely useful information
(and a sign that reads as American on an Indian road is a clue that the
reading is wrong) but it must not be the thing the main head has to learn.

Speed limits are deliberately ONE class. There are too many possible values
to enumerate - 20, 25, 30, ... 120, and India posts 15 and 65 as well - and a
fixed list cannot read a value it was never shown. The value is read by a
separate digit head, on the interior of the sign alone. See digits().

    python -m nv.signgen sheet out.png     contact sheet of every class
    python -m nv.signgen count
"""
import numpy as np
import cv2

from . import glyphs as G
from .glyphs import Pen
from .palette import col

S = 320                       # canonical face size, px


# ===================================================================== #
#  PLATES                                                               #
#  Each returns (canvas BGRA, inner box) where the inner box is the      #
#  normalised rectangle a symbol may use. A triangle's usable area is    #
#  not its bounding box, and getting that wrong puts a pedestrian's head #
#  outside the sign.                                                     #
# ===================================================================== #
def _canvas(w=S, h=S):
    return np.zeros((h, w, 4), np.uint8)


def _fill(img, pts, color):
    cv2.fillPoly(img, [np.array(pts, np.int32)], (*color, 255), cv2.LINE_AA)


def _disc(img, c, r, color):
    cv2.circle(img, c, int(r), (*color, 255), -1, cv2.LINE_AA)


def _scale_pts(pts, k, about):
    cx, cy = about
    return [(cx + (x - cx) * k, cy + (y - cy) * k) for x, y in pts]


def plate_ring(rng, red="red", fill="white", rim=True, ring=0.235):
    """Prohibitory: white disc inside a red ring. `ring` is the ring width as
    a fraction of the radius - real ones run 0.20 to 0.27 and a model that
    has only seen one width mistakes a thick-ringed Indian plate for a
    no-entry disc."""
    img = _canvas()
    c = (S // 2, S // 2)
    if rim:
        _disc(img, c, S * 0.500, col("white", rng))
    _disc(img, c, S * 0.482, col(red, rng))
    ri = S * 0.482 * (1.0 - ring)
    _disc(img, c, ri, col(fill, rng))
    k = (ri / S) * 0.98
    return img, (0.5 - k * 0.72, 0.5 - k * 0.72, 0.5 + k * 0.72, 0.5 + k * 0.72)


def plate_disc(rng, fill="blue", rim=True):
    img = _canvas()
    c = (S // 2, S // 2)
    if rim:
        _disc(img, c, S * 0.500, col("white", rng))
    _disc(img, c, S * 0.482, col(fill, rng))
    return img, (0.16, 0.16, 0.84, 0.84)


def plate_tri(rng, border="red", fill="white", bw=0.155):
    img = _canvas()
    outer = [(0.5 * S, 0.035 * S), (0.972 * S, 0.900 * S), (0.028 * S, 0.900 * S)]
    cen = (0.5 * S, (0.035 + 0.900 + 0.900) / 3 * S)
    _fill(img, outer, col(border, rng))
    _fill(img, _scale_pts(outer, 1.0 - bw * 2.0, cen), col(fill, rng))
    return img, (0.275, 0.355, 0.725, 0.835)


def plate_tri_down(rng, border="red", fill="white", bw=0.17):
    img = _canvas()
    outer = [(0.028 * S, 0.090 * S), (0.972 * S, 0.090 * S), (0.5 * S, 0.955 * S)]
    cen = (0.5 * S, (0.090 + 0.090 + 0.955) / 3 * S)
    _fill(img, outer, col(border, rng))
    _fill(img, _scale_pts(outer, 1.0 - bw * 2.0, cen), col(fill, rng))
    return img, (0.235, 0.185, 0.765, 0.545)


def plate_oct(rng, fill="red", rim="white"):
    img = _canvas()
    r = 0.492 * S
    pts = [(S / 2 + r * np.cos(np.pi / 8 + i * np.pi / 4),
            S / 2 + r * np.sin(np.pi / 8 + i * np.pi / 4)) for i in range(8)]
    _fill(img, pts, col(rim, rng))
    _fill(img, _scale_pts(pts, 0.935, (S / 2, S / 2)), col(fill, rng))
    _fill(img, _scale_pts(pts, 0.845, (S / 2, S / 2)), col(rim, rng))
    _fill(img, _scale_pts(pts, 0.800, (S / 2, S / 2)), col(fill, rng))
    return img, (0.105, 0.330, 0.895, 0.670)


def plate_diamond(rng, fill="yellow", border="black", bw=0.055):
    img = _canvas()
    pts = [(0.5 * S, 0.028 * S), (0.972 * S, 0.5 * S),
           (0.5 * S, 0.972 * S), (0.028 * S, 0.5 * S)]
    _fill(img, pts, col(border, rng))
    _fill(img, _scale_pts(pts, 1.0 - bw * 2, (S / 2, S / 2)), col(fill, rng))
    _fill(img, _scale_pts(pts, 1.0 - bw * 2 - 0.035, (S / 2, S / 2)),
          col(border, rng))
    _fill(img, _scale_pts(pts, 1.0 - bw * 2 - 0.075, (S / 2, S / 2)),
          col(fill, rng))
    return img, (0.265, 0.265, 0.735, 0.735)


def plate_rect(rng, fill="white", border="black", w=S, h=S, bw=0.045,
               radius=0.05):
    img = _canvas(w, h)
    m = min(w, h)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (*col(border, rng), 255), -1)
    pad = int(bw * m)
    cv2.rectangle(img, (pad, pad), (w - 1 - pad, h - 1 - pad),
                  (*col(fill, rng), 255), -1)
    pad2 = pad + max(1, int(0.022 * m))
    cv2.rectangle(img, (pad2, pad2), (w - 1 - pad2, h - 1 - pad2),
                  (*col(border, rng), 255), max(1, int(0.022 * m)))
    return img, (0.10, 0.10, 0.90, 0.90)


def plate_square(rng, fill="blue", border="white", bw=0.05):
    img = _canvas()
    cv2.rectangle(img, (0, 0), (S - 1, S - 1), (*col(border, rng), 255), -1)
    p = int(bw * S)
    cv2.rectangle(img, (p, p), (S - 1 - p, S - 1 - p), (*col(fill, rng), 255), -1)
    return img, (0.16, 0.16, 0.84, 0.84)


def plate_pent(rng, fill=(60, 230, 190), border="black"):
    """US school advance warning - a pentagon, point up, fluorescent
    yellow-green. Nothing else on the road is that colour or that shape,
    which makes it one of the easiest classes once it is in the training
    set at all."""
    img = _canvas()
    pts = [(0.5 * S, 0.025 * S), (0.975 * S, 0.385 * S), (0.800 * S, 0.975 * S),
           (0.200 * S, 0.975 * S), (0.025 * S, 0.385 * S)]
    _fill(img, pts, col(border, rng))
    _fill(img, _scale_pts(pts, 0.90, (0.5 * S, 0.60 * S)), col(fill, rng))
    return img, (0.235, 0.300, 0.765, 0.830)


def plate_noentry(rng, red="red", bar="white"):
    img = _canvas()
    c = (S // 2, S // 2)
    _disc(img, c, S * 0.500, col("white", rng))
    _disc(img, c, S * 0.482, col(red, rng))
    bw, bh = 0.64, 0.165
    cv2.rectangle(img, (int((0.5 - bw / 2) * S), int((0.5 - bh / 2) * S)),
                  (int((0.5 + bw / 2) * S), int((0.5 + bh / 2) * S)),
                  (*col(bar, rng), 255), -1)
    return img, (0.0, 0.0, 1.0, 1.0)


def plate_crossbuck(rng):
    img = _canvas()
    for ang in (45, -45):
        M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, 1.0)
        bar = _canvas()
        cv2.rectangle(bar, (int(0.03 * S), int(0.40 * S)),
                      (int(0.97 * S), int(0.60 * S)),
                      (*col("white", rng), 255), -1)
        cv2.rectangle(bar, (int(0.03 * S), int(0.40 * S)),
                      (int(0.97 * S), int(0.60 * S)),
                      (*col("black", rng), 255), max(1, int(0.012 * S)))
        bar = cv2.warpAffine(bar, M, (S, S), flags=cv2.INTER_LINEAR)
        a = bar[:, :, 3:4].astype(np.float32) / 255.0
        img[:] = (img.astype(np.float32) * (1 - a) +
                  bar.astype(np.float32) * a).astype(np.uint8)
    return img, (0.0, 0.0, 1.0, 1.0)


# What colour shows THROUGH a glyph's cut-outs. A striped barrier, a bus
# window and a gradient percentage are all holes in the ink, and a hole is
# only visible if it is painted the colour of the plate behind it.
PLATE_FILL_DEFAULT = {
    "ring": "white", "disc": "blue", "tri": "white", "tridown": "white",
    "oct": "red", "diamond": "yellow", "rect": "white", "square": "blue",
    "pent": (60, 230, 190), "noentry": "red", "crossbuck": "white",
}

PLATES = {
    "ring": plate_ring, "disc": plate_disc, "tri": plate_tri,
    "tridown": plate_tri_down, "oct": plate_oct, "diamond": plate_diamond,
    "rect": plate_rect, "square": plate_square, "pent": plate_pent,
    "noentry": plate_noentry, "crossbuck": plate_crossbuck,
}


# ===================================================================== #
#  CLASS TABLE                                                          #
#  r = recipe: plate + what goes on it. Several recipes per class means  #
#  several countries' renderings of the same meaning.                   #
# ===================================================================== #
def r(region, plate, glyph=None, ink="black", text=None, text_h=0.42,
      sub=None, slash=None, **kw):
    return dict(region=region, plate=plate, glyph=glyph, ink=ink, text=text,
                text_h=text_h, sub=sub, slash=slash, kw=kw)


_IN, _EU, _US = "IN", "EU", "US"

CLASSES = {
    # ------------------------------------------------- prohibitory / stop
    "stop": [
        r(_IN, "oct", text="STOP", ink="white", text_h=0.46),
        r(_EU, "oct", text="STOP", ink="white", text_h=0.46),
        r(_US, "oct", text="STOP", ink="white", text_h=0.50),
    ],
    "give_way": [
        r(_IN, "tridown", text="GIVE WAY", ink="red", text_h=0.17),
        r(_EU, "tridown"),
        r(_US, "tridown", text="YIELD", ink="red", text_h=0.22),
    ],
    "no_entry": [
        r(_IN, "noentry"), r(_EU, "noentry"),
        r(_US, "rect", text="DO NOT\nENTER", ink="red", text_h=0.17,
          plate_kw=dict(fill="white")),
    ],
    "no_left_turn": [
        r(_IN, "ring", glyph="bent_left", slash="down"),
        r(_EU, "ring", glyph="bent_left", slash="down"),
        r(_US, "ring", glyph="bent_left", slash="down"),
    ],
    "no_right_turn": [
        r(_IN, "ring", glyph="bent_right", slash="down"),
        r(_EU, "ring", glyph="bent_right", slash="down"),
        r(_US, "ring", glyph="bent_right", slash="down"),
    ],
    "no_u_turn": [
        r(_IN, "ring", glyph="uturn", slash="down"),
        r(_EU, "ring", glyph="uturn", slash="down"),
        r(_US, "ring", glyph="uturn", slash="down"),
    ],
    "no_overtaking": [
        r(_IN, "ring", glyph="overtake"), r(_EU, "ring", glyph="overtake"),
        r(_US, "rect", text="DO NOT\nPASS", text_h=0.17,
          plate_kw=dict(w=int(S * 0.98), h=int(S * 1.14))),
    ],
    "no_parking": [
        r(_IN, "ring", glyph=None, slash="down", plate_kw=dict(fill="blue")),
        r(_EU, "ring", glyph=None, slash="down", plate_kw=dict(fill="blue")),
        r(_US, "rect", text="NO\nPARKING", ink="red", text_h=0.17,
          plate_kw=dict(w=int(S * 0.98), h=int(S * 1.14))),
    ],
    "no_stopping": [
        r(_IN, "ring", glyph="cross_bars", ink="red",
          plate_kw=dict(fill="blue")),
        r(_EU, "ring", glyph="cross_bars", ink="red",
          plate_kw=dict(fill="blue")),
        r(_US, "rect", text="NO\nSTOPPING", ink="red", text_h=0.17,
          plate_kw=dict(w=int(S * 0.98), h=int(S * 1.14))),
    ],
    "no_horn": [
        r(_IN, "ring", glyph="horn", slash="down"),
        r(_EU, "ring", glyph="horn", slash="down"),
    ],
    "no_trucks": [
        r(_IN, "ring", glyph="truck"), r(_EU, "ring", glyph="truck"),
        r(_US, "ring", glyph="truck", slash="down"),
    ],
    "no_cycles": [
        r(_IN, "ring", glyph="cycle"), r(_EU, "ring", glyph="cycle"),
        r(_US, "ring", glyph="cycle", slash="down"),
    ],
    "no_pedestrians": [
        r(_IN, "ring", glyph="ped", slash="down"),
        r(_EU, "ring", glyph="ped", slash="down"),
    ],
    "speed_limit": [
        r(_IN, "ring", text="@SPEED", text_h=0.56),
        r(_EU, "ring", text="@SPEED", text_h=0.56),
        r(_US, "rect", text="SPEED\nLIMIT\n@SPEED", text_h=0.20),
    ],
    "end_speed_limit": [
        r(_EU, "ring", text="@SPEED", text_h=0.56, ink=(96, 96, 96),
          plate_kw=dict(red="white"), slash="grey"),
        r(_IN, "ring", text="@SPEED", text_h=0.56, ink=(96, 96, 96),
          plate_kw=dict(red="white"), slash="grey"),
    ],
    "height_limit": [
        r(_IN, "ring", glyph="height"), r(_EU, "ring", glyph="height"),
    ],
    "weight_limit": [
        r(_IN, "ring", glyph="weight"), r(_EU, "ring", glyph="weight"),
    ],
    "width_limit": [
        r(_IN, "ring", glyph="width"), r(_EU, "ring", glyph="width"),
    ],

    # ---------------------------------------------------------- mandatory
    "turn_left_ahead": [
        r(_IN, "disc", glyph="bent_left", ink="white"),
        r(_EU, "disc", glyph="bent_left", ink="white"),
        r(_US, "rect", glyph="bent_left", ink="black"),
    ],
    "turn_right_ahead": [
        r(_IN, "disc", glyph="bent_right", ink="white"),
        r(_EU, "disc", glyph="bent_right", ink="white"),
        r(_US, "rect", glyph="bent_right", ink="black"),
    ],
    "ahead_only": [
        r(_IN, "disc", glyph="straight", ink="white"),
        r(_EU, "disc", glyph="straight", ink="white"),
        r(_US, "rect", glyph="straight", ink="black"),
    ],
    "keep_left": [
        r(_IN, "disc", glyph="diag_left", ink="white"),
        r(_EU, "disc", glyph="diag_left", ink="white"),
    ],
    "keep_right": [
        r(_IN, "disc", glyph="diag_right", ink="white"),
        r(_EU, "disc", glyph="diag_right", ink="white"),
        r(_US, "rect", glyph="diag_right", ink="black"),
    ],
    "ahead_or_left": [
        r(_IN, "disc", glyph="fork_left", ink="white"),
        r(_EU, "disc", glyph="fork_left", ink="white"),
    ],
    "ahead_or_right": [
        r(_IN, "disc", glyph="fork_right", ink="white"),
        r(_EU, "disc", glyph="fork_right", ink="white"),
    ],
    "roundabout_mandatory": [
        r(_IN, "disc", glyph="roundabout", ink="white"),
        r(_EU, "disc", glyph="roundabout", ink="white"),
    ],
    "cycle_track": [
        r(_IN, "disc", glyph="cycle", ink="white"),
        r(_EU, "disc", glyph="cycle", ink="white"),
    ],
    "pedestrian_only": [
        r(_IN, "disc", glyph="ped", ink="white"),
        r(_EU, "disc", glyph="ped", ink="white"),
    ],

    # ------------------------------------------------------------ warning
    "pedestrian_crossing": [
        r(_IN, "tri", glyph="ped_zebra"), r(_EU, "tri", glyph="ped_zebra"),
        r(_US, "diamond", glyph="ped"),
        r(_US, "pent", glyph="ped"),
    ],
    "school_ahead": [
        r(_IN, "tri", glyph="children"), r(_EU, "tri", glyph="children"),
        r(_US, "pent", glyph="children"),
    ],
    "speed_breaker": [
        r(_IN, "tri", glyph="hump"), r(_EU, "tri", glyph="hump"),
        r(_US, "diamond", glyph="hump"),
        r(_US, "diamond", text="BUMP", text_h=0.22),
    ],
    "rough_road": [
        r(_IN, "tri", glyph="rough"), r(_EU, "tri", glyph="rough"),
        r(_US, "diamond", glyph="rough"),
    ],
    "narrow_road": [
        r(_IN, "tri", glyph="narrow"), r(_EU, "tri", glyph="narrow"),
        r(_US, "diamond", glyph="narrow"),
    ],
    "narrow_bridge": [
        r(_IN, "tri", glyph="narrow_bridge"), r(_EU, "tri", glyph="narrow_bridge"),
        r(_US, "diamond", glyph="narrow_bridge"),
    ],
    "curve_left": [
        r(_IN, "tri", glyph="curve_left"), r(_EU, "tri", glyph="curve_left"),
        r(_US, "diamond", glyph="curve_left"),
    ],
    "curve_right": [
        r(_IN, "tri", glyph="curve_right"), r(_EU, "tri", glyph="curve_right"),
        r(_US, "diamond", glyph="curve_right"),
    ],
    "hairpin_left": [
        r(_IN, "tri", glyph="hairpin_left"), r(_EU, "tri", glyph="hairpin_left"),
        r(_US, "diamond", glyph="hairpin_left"),
    ],
    "hairpin_right": [
        r(_IN, "tri", glyph="hairpin_right"),
        r(_EU, "tri", glyph="hairpin_right"),
        r(_US, "diamond", glyph="hairpin_right"),
    ],
    "double_bend": [
        r(_IN, "tri", glyph="double_bend"), r(_EU, "tri", glyph="double_bend"),
        r(_US, "diamond", glyph="double_bend"),
    ],
    "cross_road": [
        r(_IN, "tri", glyph="cross_roads"), r(_EU, "tri", glyph="cross_roads"),
        r(_US, "diamond", glyph="cross_roads"),
    ],
    "side_road_left": [
        r(_IN, "tri", glyph="side_left"), r(_EU, "tri", glyph="side_left"),
        r(_US, "diamond", glyph="side_left"),
    ],
    "side_road_right": [
        r(_IN, "tri", glyph="side_right"), r(_EU, "tri", glyph="side_right"),
        r(_US, "diamond", glyph="side_right"),
    ],
    "t_junction": [
        r(_IN, "tri", glyph="t_junction"), r(_EU, "tri", glyph="t_junction"),
        r(_US, "diamond", glyph="t_junction"),
    ],
    "y_junction": [
        r(_IN, "tri", glyph="y_junction"), r(_EU, "tri", glyph="y_junction"),
    ],
    "merge_ahead": [
        r(_IN, "tri", glyph="merge_right"), r(_EU, "tri", glyph="merge_right"),
        r(_US, "diamond", glyph="merge_right"),
    ],
    "roundabout_ahead": [
        r(_IN, "tri", glyph="roundabout"), r(_EU, "tri", glyph="roundabout"),
        r(_US, "diamond", glyph="roundabout"),
    ],
    "railway_gated": [
        r(_IN, "tri", glyph="gate"), r(_EU, "tri", glyph="gate"),
    ],
    "railway_ungated": [
        r(_IN, "tri", glyph="train"), r(_EU, "tri", glyph="train"),
        r(_US, "disc", glyph="letter_RX", ink="black",
          plate_kw=dict(fill="yellow")),
    ],
    "slippery_road": [
        r(_IN, "tri", glyph="slippery"), r(_EU, "tri", glyph="slippery"),
        r(_US, "diamond", glyph="slippery"),
    ],
    "loose_gravel": [
        r(_IN, "tri", glyph="gravel"), r(_EU, "tri", glyph="gravel"),
        r(_US, "diamond", glyph="gravel"),
    ],
    "falling_rocks": [
        r(_IN, "tri", glyph="rocks"), r(_EU, "tri", glyph="rocks"),
        r(_US, "diamond", glyph="rocks"),
    ],
    "cattle": [
        r(_IN, "tri", glyph="cow"), r(_EU, "tri", glyph="cow"),
        r(_US, "diamond", glyph="cow"),
    ],
    "men_at_work": [
        r(_IN, "tri", glyph="worker"), r(_EU, "tri", glyph="worker"),
        r(_US, "diamond", glyph="worker", plate_kw=dict(fill="orange")),
        r(_IN, "diamond", glyph="worker", plate_kw=dict(fill="orange")),
    ],
    "dangerous_dip": [
        r(_IN, "tri", glyph="dip"), r(_EU, "tri", glyph="dip"),
        r(_US, "diamond", glyph="dip"),
    ],
    "barrier_ahead": [
        r(_IN, "tri", glyph="barrier"), r(_EU, "tri", glyph="barrier"),
    ],
    "steep_ascent": [
        r(_IN, "tri", glyph="steep_up"), r(_EU, "tri", glyph="steep_up"),
        r(_US, "diamond", glyph="steep_up"),
    ],
    "steep_descent": [
        r(_IN, "tri", glyph="steep_down"), r(_EU, "tri", glyph="steep_down"),
        r(_US, "diamond", glyph="steep_down"),
    ],
    "cycle_crossing": [
        r(_IN, "tri", glyph="cycle"), r(_EU, "tri", glyph="cycle"),
        r(_US, "diamond", glyph="cycle"),
    ],
    "gap_in_median": [
        r(_IN, "tri", glyph="gap_median"), r(_EU, "tri", glyph="gap_median"),
    ],
    "two_way_traffic": [
        r(_IN, "tri", glyph="two_way"), r(_EU, "tri", glyph="two_way"),
        r(_US, "diamond", glyph="two_way"),
    ],
    "traffic_signal_ahead": [
        r(_IN, "tri", glyph="signal"), r(_EU, "tri", glyph="signal"),
        r(_US, "diamond", glyph="signal"),
    ],
    "pedestrian_subway": [
        r(_IN, "tri", glyph="ped_subway"), r(_EU, "square", glyph="ped_subway",
                                             ink="white"),
    ],
    "stop_ahead": [
        r(_US, "diamond", glyph="oct_small"),
        r(_IN, "tri", glyph="oct_small"),
    ],
    "priority_road": [
        r(_EU, "diamond", glyph="diamond_small", plate_kw=dict(fill="yellow")),
    ],
    "crossbuck": [r(_US, "crossbuck")],
    "wrong_way": [
        r(_US, "rect", text="WRONG\nWAY", ink="white",
          plate_kw=dict(fill="red", border="white", w=int(S * 1.05),
                        h=int(S * 0.86))),
    ],
    "one_way": [
        r(_US, "rect", glyph="oneway_right", ink="white",
          plate_kw=dict(fill="black", border="white", w=int(S * 1.95),
                        h=int(S * 0.70))),
        r(_IN, "rect", glyph="oneway_right", ink="white",
          plate_kw=dict(fill="blue", border="white", w=int(S * 1.95),
                        h=int(S * 0.70))),
        r(_IN, "rect", glyph="oneway_left", ink="white",
          plate_kw=dict(fill="blue", border="white", w=int(S * 1.95),
                        h=int(S * 0.70))),
    ],

    # ------------------------------------------------------- informatory
    "parking": [
        r(_IN, "square", glyph="letter_P", ink="white"),
        r(_EU, "square", glyph="letter_P", ink="white"),
        r(_US, "rect", glyph="letter_P", ink="black"),
    ],
    "hospital": [
        r(_IN, "square", glyph="letter_H", ink="white"),
        r(_EU, "square", glyph="letter_H", ink="white"),
    ],
    "first_aid": [
        r(_IN, "square", glyph="first_aid", ink="white"),
        r(_EU, "square", glyph="first_aid", ink="white"),
    ],
    "fuel_station": [
        r(_IN, "square", glyph="fuel", ink="white"),
        r(_EU, "square", glyph="fuel", ink="white"),
    ],
    "bus_stop": [
        r(_IN, "square", glyph="bus", ink="white"),
        r(_EU, "square", glyph="bus", ink="white"),
    ],
}

# Classes the detector LEARNS but never REPORTS as a road sign. Keeping them
# as named classes rather than one blob of 'background' is the single
# cheapest accuracy win available: a round shop sign that the network can
# call nx_shop_round is a round shop sign, whereas a network with nowhere to
# put it has to call it the nearest real sign it knows, with whatever
# confidence that implies. Measured on the previous build, two such classes
# accounted for 119 of 218 reported detections on one real drive.
NEGATIVE = [
    "nx_billboard", "nx_tail_light", "nx_number_plate", "nx_shop_round",
    "nx_clock", "nx_cone", "nx_barrel", "nx_road_marking", "nx_foliage",
    "nx_window", "nx_wheel", "nx_signal_housing", "nx_text_board",
    "nx_flat", "nx_person",
]
BACKGROUND = "background"

NAMES = sorted(CLASSES.keys())
ALL_LABELS = NAMES + NEGATIVE + [BACKGROUND]
REPORTABLE = set(NAMES)
LABEL_IDX = {n: i for i, n in enumerate(ALL_LABELS)}
REGIONS = ["IN", "EU", "US"]
REGION_IDX = {x: i for i, x in enumerate(REGIONS)}

# Which classes carry a numeric value the digit head must read.
NUMERIC = {"speed_limit", "end_speed_limit"}
SPEED_VALUES_IN = [15, 20, 25, 30, 40, 50, 60, 65, 70, 80, 100]
SPEED_VALUES_EU = [20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130]
SPEED_VALUES_US = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]


# ===================================================================== #
#  GLYPH DISPATCH                                                       #
# ===================================================================== #
def _draw_glyph(name, pen, ink, rng, bg=(255, 255, 255)):
    f = {
        "straight": lambda: G.a_straight(pen, ink),
        "bent_left": lambda: G.a_bent(pen, ink, "left"),
        "bent_right": lambda: G.a_bent(pen, ink, "right"),
        "diag_left": lambda: G.a_diag(pen, ink, "left"),
        "diag_right": lambda: G.a_diag(pen, ink, "right"),
        "uturn": lambda: G.a_uturn(pen, ink, "left"),
        "fork_left": lambda: G.a_fork(pen, ink, "left"),
        "fork_right": lambda: G.a_fork(pen, ink, "right"),
        "two_way": lambda: G.a_two_way(pen, ink),
        "ped": lambda: G.g_pedestrian(pen, ink),
        "ped_zebra": lambda: G.g_pedestrian(pen, ink, zebra=True),
        "children": lambda: G.g_children(pen, ink),
        "worker": lambda: G.g_worker(pen, ink),
        "cycle": lambda: G.g_cycle(pen, ink),
        "truck": lambda: G.g_truck(pen, ink),
        "bus": lambda: G.g_bus(pen, ink, bg=bg),
        "cow": lambda: G.g_cow(pen, ink),
        "train": lambda: G.g_train(pen, ink),
        "gate": lambda: G.g_gate(pen, ink, bg=bg),
        "signal": lambda: G.g_traffic_signal(pen, ink),
        "horn": lambda: G.g_horn(pen, ink),
        "barrier": lambda: G.g_barrier(pen, ink, bg=bg),
        "cross_roads": lambda: G.g_cross_roads(pen, ink),
        "side_left": lambda: G.g_side_road(pen, ink, "left"),
        "side_right": lambda: G.g_side_road(pen, ink, "right"),
        "t_junction": lambda: G.g_t_junction(pen, ink),
        "y_junction": lambda: G.g_y_junction(pen, ink),
        "merge_right": lambda: G.g_merge(pen, ink, "right"),
        "roundabout": lambda: G.g_roundabout(pen, ink),
        "curve_left": lambda: G.g_curve(pen, ink, "left"),
        "curve_right": lambda: G.g_curve(pen, ink, "right"),
        "hairpin_left": lambda: G.g_curve(pen, ink, "left", hairpin=True),
        "hairpin_right": lambda: G.g_curve(pen, ink, "right", hairpin=True),
        "double_bend": lambda: G.g_curve(pen, ink, "left", double=True),
        "narrow": lambda: G.g_narrow(pen, ink),
        "narrow_bridge": lambda: G.g_narrow_bridge(pen, ink),
        "hump": lambda: G.g_hump(pen, ink),
        "dip": lambda: G.g_hump(pen, ink, dip=True),
        "rough": lambda: G.g_rough(pen, ink),
        "slippery": lambda: G.g_slippery(pen, ink),
        "gravel": lambda: G.g_gravel(pen, ink),
        "rocks": lambda: G.g_rocks(pen, ink),
        "steep_up": lambda: G.g_steep(
            pen, ink, down=False, bg=bg,
            pct=f"{int(rng.choice([5,8,10,12,15]))}%"),
        "steep_down": lambda: G.g_steep(
            pen, ink, down=True, bg=bg,
            pct=f"{int(rng.choice([5,8,10,12,15]))}%"),
        "gap_median": lambda: G.g_gap_median(pen, ink),
        "ped_subway": lambda: G.g_pedestrian_subway(pen, ink),
        "first_aid": lambda: G.g_first_aid(pen, ink),
        "fuel": lambda: G.g_fuel(pen, ink),
        "height": lambda: G.g_height(pen, ink,
                                     f"{rng.choice(['3.5','4.2','4.5','5.0'])}m"),
        "weight": lambda: G.g_weight(pen, ink,
                                     f"{rng.choice(['3t','5t','7.5t','10t'])}"),
        "width": lambda: G.g_weight(pen, ink,
                                    f"{rng.choice(['2.0m','2.5m','3.0m'])}"),
        "letter_P": lambda: G.g_letter(pen, ink, "P"),
        "letter_H": lambda: G.g_letter(pen, ink, "H"),
        "letter_RX": lambda: G.g_letter(pen, ink, "RX", h=0.44),
        "cross_bars": lambda: (G.slash(pen, ink, side="down"),
                               G.slash(pen, ink, side="up")),
        "overtake": lambda: _overtake(pen, rng),
        "oneway_left": lambda: _oneway(pen, ink, "left", bg),
        "oneway_right": lambda: _oneway(pen, ink, "right", bg),
        "oct_small": lambda: _oct_small(pen, rng),
        "diamond_small": lambda: _diamond_small(pen, rng),
    }.get(name)
    if f:
        f()


def _overtake(pen, rng):
    """Two cars abreast, the overtaking one red. The red car is the whole
    signal here - in grey it is indistinguishable from 'two-way traffic'."""
    sub = Pen(pen.img, (pen.x0 + 0.02 * pen.w, pen.y0 + 0.10 * pen.h,
                        pen.x0 + 0.52 * pen.w, pen.y0 + 0.92 * pen.h))
    G.g_car(sub, col("red", rng))
    sub2 = Pen(pen.img, (pen.x0 + 0.48 * pen.w, pen.y0 + 0.10 * pen.h,
                         pen.x0 + 0.98 * pen.w, pen.y0 + 0.92 * pen.h))
    G.g_car(sub2, col("black", rng))


def _oneway(pen, ink, side, bg):
    """MUTCD R6-1 and its Indian cousin: one big arrow filling a wide plate,
    with the legend printed ON the arrow in the plate colour. The previous
    version stacked the text under a thin arrow on a square plate and the
    word ran off the edge, so every one_way sample was training the network
    on the word 'RONWA'."""
    if side == "right":
        pen.rect(0.00, 0.28, 0.78, 0.72, ink)
        pen.poly([(1.00, 0.50), (0.78, 0.10), (0.78, 0.90)], ink)
        pen.text("ONE WAY", 0.38, 0.50, 0.32, bg, wide=True, max_w=0.70)
    else:
        pen.rect(0.22, 0.28, 1.00, 0.72, ink)
        pen.poly([(0.00, 0.50), (0.22, 0.10), (0.22, 0.90)], ink)
        pen.text("ONE WAY", 0.62, 0.50, 0.32, bg, wide=True, max_w=0.70)


def _oct_small(pen, rng):
    cx, cy, rr = 0.5, 0.5, 0.33
    pts = [(cx + rr * np.cos(np.pi / 8 + i * np.pi / 4),
            cy + rr * np.sin(np.pi / 8 + i * np.pi / 4)) for i in range(8)]
    pen.poly(pts, col("red", rng))
    pen.text("STOP", 0.5, 0.5, 0.14, col("white", rng))


def _diamond_small(pen, rng):
    pen.poly([(0.5, 0.14), (0.86, 0.5), (0.5, 0.86), (0.14, 0.5)],
             col("yellow", rng))


# ===================================================================== #
#  RENDER                                                               #
# ===================================================================== #
def _plate_call(plate, rng, kw):
    fn = PLATES[plate]
    if plate == "rect":
        w = kw.pop("w", None) or int(S * 1.0)
        h = kw.pop("h", None) or int(S * 1.0)
        return fn(rng, w=w, h=h, **kw)
    return fn(rng, **kw)


def render(name, variant=None, rng=None, value=None, region=None):
    """-> (rgba, meta). `variant` picks which country's rendering; None means
    choose at random, weighted toward India because that is the road this is
    actually going to run on."""
    rng = rng or np.random.default_rng()
    recipes = CLASSES[name]
    if region is not None:
        pool = [x for x in recipes if x["region"] == region] or recipes
    else:
        w = np.array([3.0 if x["region"] == _IN else 1.3 if x["region"] == _EU
                      else 1.0 for x in recipes])
        pool = recipes
    if variant is None:
        if region is None:
            idx = int(rng.choice(len(pool), p=w / w.sum()))
        else:
            idx = int(rng.integers(len(pool)))
    else:
        idx = variant % len(pool)
    rec = pool[idx]

    kw = dict(rec["kw"].get("plate_kw", {}))
    plate = rec["plate"]
    text = rec["text"]
    if plate == "rect" and text and "\n" in text:
        kw.setdefault("h", int(S * 1.12))
        kw.setdefault("w", int(S * 0.92))

    bg_name = kw.get("fill", PLATE_FILL_DEFAULT.get(plate, "white"))
    img, inner = _plate_call(plate, rng, kw)
    bg = col(bg_name, rng, amount=0.0)
    ink = col(rec["ink"], rng)
    pen_box = (inner[0] * img.shape[1], inner[1] * img.shape[0],
               inner[2] * img.shape[1], inner[3] * img.shape[0])
    pen = Pen(img, pen_box)

    if rec["glyph"]:
        _draw_glyph(rec["glyph"], pen, ink, rng, bg=bg)

    if text:
        lines = text.split("\n")
        if value is not None:
            lines = [str(value) if ln == "@SPEED" else ln for ln in lines]
        n = len(lines)
        th = rec["text_h"] if n == 1 else rec["text_h"]
        for i, ln in enumerate(lines):
            cy = 0.5 + (i - (n - 1) / 2.0) * (th * 1.30)
            pen.text(ln, 0.5, cy, th, ink,
                     wide=(plate in ("oct", "rect", "tridown")))

    if rec["slash"]:
        sc = col("red", rng) if rec["slash"] != "grey" else col("grey", rng)
        full = Pen(img, (0, 0, img.shape[1], img.shape[0]))
        if rec["slash"] == "grey":
            full.line((0.22, 0.78), (0.78, 0.22), sc, lw=0.075)
            full.line((0.27, 0.80), (0.80, 0.27), sc, lw=0.055)
        else:
            full.line((0.20, 0.20), (0.80, 0.80), sc, lw=0.115)

    meta = {"name": name, "region": rec["region"], "plate": plate,
            "value": value}
    return img, meta


def speed_value(region, rng):
    pool = {"IN": SPEED_VALUES_IN, "EU": SPEED_VALUES_EU,
            "US": SPEED_VALUES_US}[region]
    return int(rng.choice(pool))


def render_any(name, rng, region=None):
    """render() plus the numeric value a speed sign needs."""
    recipes = CLASSES[name]
    if region is None:
        w = np.array([3.0 if x["region"] == _IN else 1.3
                      if x["region"] == _EU else 1.0 for x in recipes])
        rec = recipes[int(rng.choice(len(recipes), p=w / w.sum()))]
        region = rec["region"]
    val = speed_value(region, rng) if name in NUMERIC else None
    return render(name, rng=rng, value=val, region=region)


# ===================================================================== #
#  CLI                                                                  #
# ===================================================================== #
def contact_sheet(path="signs_sheet.png", cols=12, cell=120):
    rng = np.random.default_rng(3)
    items = []
    for n in NAMES:
        for rec in CLASSES[n]:
            im, _ = render(n, rng=rng, region=rec["region"],
                           value=speed_value(rec["region"], rng)
                           if n in NUMERIC else None)
            items.append((f"{n}\n{rec['region']}", im))
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * (cell + 26), cols * cell, 3), 22, np.uint8)
    for i, (lab, im) in enumerate(items):
        rr, cc = divmod(i, cols)
        h, w = im.shape[:2]
        k = (cell - 10) / max(h, w)
        im2 = cv2.resize(im, (max(1, int(w * k)), max(1, int(h * k))))
        a = im2[:, :, 3:4].astype(np.float32) / 255.0
        y0 = rr * (cell + 26) + (cell - im2.shape[0]) // 2
        x0 = cc * cell + (cell - im2.shape[1]) // 2
        roi = sheet[y0:y0 + im2.shape[0], x0:x0 + im2.shape[1]]
        roi[:] = (roi * (1 - a) + im2[:, :, :3] * a).astype(np.uint8)
        cv2.putText(sheet, lab.split("\n")[0][:16],
                    (cc * cell + 2, rr * (cell + 26) + cell + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (190, 190, 190), 1,
                    cv2.LINE_AA)
        cv2.putText(sheet, lab.split("\n")[1],
                    (cc * cell + 2, rr * (cell + 26) + cell + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (120, 170, 230), 1,
                    cv2.LINE_AA)
    cv2.imwrite(path, sheet)
    return path, len(items)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "sheet":
        p, n = contact_sheet(sys.argv[2] if len(sys.argv) > 2
                             else "signs_sheet.png")
        print(f"{n} renderings -> {p}")
    else:
        print(f"{len(NAMES)} sign classes, "
              f"{sum(len(v) for v in CLASSES.values())} regional renderings")
        print(f"{len(NEGATIVE)} negative classes, "
              f"{len(ALL_LABELS)} labels total")
        byr = {}
        for n in NAMES:
            for rc in CLASSES[n]:
                byr[rc["region"]] = byr.get(rc["region"], 0) + 1
        print("per region:", byr)
