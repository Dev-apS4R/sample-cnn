"""
scenegen - turns a clean sign face into something a dash cam would produce.

A network trained on clean renderings learns clean renderings. The gap
between a vector-perfect 320 px face and a 26 px smear seen through a dirty
windscreen at dusk is the entire problem, and closing it is what this file
does. Every transform here corresponds to something that physically happens
between the sign and the sensor:

    geometry   the sign is a flat plate seen off-axis, so a homography; it
               is bolted to a pole, so there is usually a pole and often a
               rectangular backing plate; it has been hit, so it may be bent
    optics     distance -> small, then resampled large again, which is why
               training at a fixed 64 px with a random intermediate size
               matters more than training at high resolution
    motion     the car is moving, so directional blur along the apparent
               motion; the lens may be out of focus
    light      sun behind the sign (silhouette), sun on the sign (glare and
               clipping), shadow of a tree across half of it, dusk, night
               with headlights - and at night a retroreflective sign is
               BRIGHTER than its surroundings, not darker, which is the one
               thing a naive brightness augmentation gets backwards
    weather    haze lifts the black point and desaturates; rain puts streaks
               on the windscreen; droplets refract
    ageing     Indian roadside signs fade hard - red goes pink, blue goes
               grey - and collect dirt, rust and stickers
    sensor     noise that rises as light falls, chroma subsampling, JPEG

The negatives matter as much as the positives. A detector that has never
been shown a tail light, a round shop sign or a number plate will call them
signs, and on real footage those are not rare - they are most of what the
proposal stage returns.
"""
import cv2
import numpy as np

from . import realdata as RD
from . import signgen as SG
from .palette import col

CROP = 64            # what the network sees


# ===================================================================== #
#  SMALL UTILITIES                                                      #
# ===================================================================== #
def _clip(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def _rand_bgr(rng, lo=0, hi=255):
    return tuple(int(v) for v in rng.integers(lo, hi + 1, 3))


def smooth_noise(rng, h, w, scale=8, octaves=3):
    """Cheap fractal noise in [0,1]. Used for dirt, cloud, foliage and haze."""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        sh = max(2, h // (scale * (2 ** o) // 2 or 1))
        sw = max(2, w // (scale * (2 ** o) // 2 or 1))
        n = rng.random((sh, sw)).astype(np.float32)
        out += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    out /= max(tot, 1e-6)
    return np.clip(out, 0, 1)


def motion_blur(img, length, angle_deg):
    if length < 2:
        return img
    k = np.zeros((length, length), np.float32)
    cv2.line(k, (0, length // 2), (length - 1, length // 2), 1.0, 1)
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5),
                                angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    s = k.sum()
    if s <= 0:
        return img
    return cv2.filter2D(img, -1, k / s, borderType=cv2.BORDER_REPLICATE)


def jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


# ===================================================================== #
#  BACKGROUNDS                                                          #
#  Not photographs - procedural road furniture. The point is not realism #
#  for its own sake but that the CONTEXT behind a sign varies: sky,      #
#  foliage, a wall, another vehicle, a building. A network trained with  #
#  one background type keys on it.                                      #
# ===================================================================== #
def bg_sky(rng, h, w):
    top = np.array([rng.integers(140, 215), rng.integers(120, 195),
                    rng.integers(95, 175)], np.float32)
    bot = np.array([rng.integers(190, 250), rng.integers(185, 245),
                    rng.integers(180, 240)], np.float32)
    g = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    img = top[None, None, :] * (1 - g) + bot[None, None, :] * g
    img = np.repeat(img, w, axis=1)
    cl = smooth_noise(rng, h, w, scale=4, octaves=3)[:, :, None]
    img = img * (1 - 0.22 * cl) + 250 * 0.22 * cl
    return _clip(img)


def bg_foliage(rng, h, w):
    base = np.zeros((h, w, 3), np.float32)
    base[:, :, 0] = rng.integers(30, 85)
    base[:, :, 1] = rng.integers(70, 145)
    base[:, :, 2] = rng.integers(25, 80)
    n = smooth_noise(rng, h, w, scale=3, octaves=4)[:, :, None]
    img = base * (0.45 + 0.9 * n)
    for _ in range(int(rng.integers(6, 20))):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        r = int(rng.integers(max(2, h // 14), max(4, h // 4)))
        cv2.circle(img, c, r, tuple(float(v) for v in
                                    (rng.integers(20, 70), rng.integers(60, 150),
                                     rng.integers(15, 70))), -1)
    return _clip(cv2.GaussianBlur(img, (0, 0), max(0.6, h / 90)))


def bg_wall(rng, h, w):
    base = np.full((h, w, 3), rng.integers(80, 205), np.float32)
    base += (rng.random((h, w, 3)).astype(np.float32) - 0.5) * 18
    n = smooth_noise(rng, h, w, scale=6, octaves=3)[:, :, None]
    base = base * (0.82 + 0.3 * n)
    if rng.random() < 0.5:                                   # brick courses
        step = max(4, h // int(rng.integers(4, 10)))
        for y in range(0, h, step):
            cv2.line(base, (0, y), (w, y), (60, 60, 65), 1)
    return _clip(base)


def bg_road(rng, h, w):
    base = np.full((h, w, 3), rng.integers(55, 135), np.float32)
    base += (rng.random((h, w, 3)).astype(np.float32) - 0.5) * 26
    if rng.random() < 0.55:
        y = int(rng.integers(0, h))
        cv2.line(base, (0, y), (w, y + int(rng.integers(-h // 3, h // 3))),
                 (235, 235, 235), max(1, h // 18))
    return _clip(base)


def bg_vehicle(rng, h, w):
    base = np.full((h, w, 3), 0, np.float32)
    base[:] = _rand_bgr(rng, 25, 215)
    cv2.rectangle(base, (0, int(h * rng.random() * 0.4)),
                  (w, h), tuple(float(v) for v in _rand_bgr(rng, 15, 90)), -1)
    if rng.random() < 0.6:                                   # a tail light
        c = (int(rng.integers(0, w)), int(rng.integers(h // 2, h)))
        cv2.circle(base, c, max(2, int(h * 0.16)), (40, 40, 225), -1)
    return _clip(base)


def bg_building(rng, h, w):
    base = np.full((h, w, 3), rng.integers(70, 190), np.float32)
    cols = max(2, int(rng.integers(2, 6)))
    rows = max(2, int(rng.integers(2, 7)))
    wc = _rand_bgr(rng, 20, 120)
    for i in range(cols):
        for j in range(rows):
            x0 = int((i + 0.22) * w / cols); x1 = int((i + 0.78) * w / cols)
            y0 = int((j + 0.22) * h / rows); y1 = int((j + 0.78) * h / rows)
            cv2.rectangle(base, (x0, y0), (x1, y1),
                          tuple(float(v) for v in wc), -1)
    return _clip(base)


BGS = [bg_sky, bg_foliage, bg_wall, bg_road, bg_vehicle, bg_building]
BG_W = np.array([0.26, 0.26, 0.16, 0.10, 0.12, 0.10])


REAL_BG_PROB = 0.70


def background(rng, h, w, real_prob=None):
    """A real Indian road or CARLA frame where one is available, and the
    procedural generator otherwise.

    The procedural backgrounds were good enough to train a network that
    scored well on its own held-out synthetic data and found 39% of real
    signs. Backgrounds are most of a crop's pixels, so if they are wrong
    the network learns to separate signs from the WRONG thing. Real road
    behind a synthetic sign is the single cheapest way to close that."""
    rp = REAL_BG_PROB if real_prob is None else real_prob
    if rp > 0 and rng.random() < rp:
        im = RD.random_bg(rng, h, w)
        if im is not None and im.size:
            return im
    f = BGS[int(rng.choice(len(BGS), p=BG_W))]
    img = f(rng, h, w).astype(np.float32)
    if rng.random() < 0.35:                   # a second layer, blended
        g = BGS[int(rng.choice(len(BGS), p=BG_W))](rng, h, w).astype(np.float32)
        m = (smooth_noise(rng, h, w, scale=3, octaves=2) > 0.5)[:, :, None]
        img = img * (~m) + g * m
    return _clip(img)


# ===================================================================== #
#  THE SIGN FACE, AGED AND LIT                                          #
# ===================================================================== #
def age_face(rgba, rng):
    """Fading, dirt, rust, stickers, dents. Applied to the face in its own
    frame, before it is placed in the world."""
    img = rgba[:, :, :3].astype(np.float32)
    a = rgba[:, :, 3].astype(np.float32)
    h, w = img.shape[:2]

    # fading: pull toward the mean, which turns red to pink and blue to grey
    if rng.random() < 0.55:
        f = rng.random() * 0.55
        img = img * (1 - f) + img.mean(axis=2, keepdims=True) * f
        img = img * (1 - 0.18 * f) + 255 * 0.18 * f

    # dirt film, heavier toward the bottom as road spray actually deposits
    if rng.random() < 0.5:
        d = smooth_noise(rng, h, w, scale=5, octaves=3)
        grad = np.linspace(0.25, 1.0, h, dtype=np.float32)[:, None]
        d = d * grad * (0.20 + 0.45 * rng.random())
        img = img * (1 - d[:, :, None]) + np.array(
            [58, 70, 82], np.float32)[None, None, :] * d[:, :, None]

    # rust / paint loss
    if rng.random() < 0.22:
        for _ in range(int(rng.integers(1, 6))):
            c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            r = int(rng.integers(max(2, w // 22), max(4, w // 7)))
            ov = np.zeros_like(img)
            cv2.circle(ov, c, r, (28, 58, 96), -1)
            m = (ov.sum(2) > 0)[:, :, None].astype(np.float32)
            m = cv2.GaussianBlur(m, (0, 0), r * 0.4)[:, :, None]
            img = img * (1 - m * 0.7) + ov * m * 0.7

    # a sticker or graffiti patch
    if rng.random() < 0.14:
        x0 = int(rng.integers(0, max(1, w - w // 4)))
        y0 = int(rng.integers(0, max(1, h - h // 4)))
        ww = int(rng.integers(w // 8, w // 3)); hh = int(rng.integers(h // 8, h // 3))
        cv2.rectangle(img, (x0, y0), (x0 + ww, y0 + hh),
                      tuple(float(v) for v in _rand_bgr(rng, 20, 235)), -1)

    # bend: a gentle local displacement, as if the plate has been struck
    if rng.random() < 0.18:
        amp = (0.02 + 0.05 * rng.random()) * w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ph = rng.random() * 6.283
        xx = xx + amp * np.sin(yy / h * 3.1 + ph)
        img = cv2.remap(img, xx, yy, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        a = cv2.remap(a, xx, yy, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    out = np.dstack([_clip(img), _clip(a)])
    return out


def mount(rgba, rng):
    """Put the plate on a pole, and sometimes on a rectangular backing
    board. Real proposals almost always include some of this furniture,
    so a network trained on bare faces sees a different object at run time."""
    h, w = rgba.shape[:2]
    pad_x = int(w * 0.35)
    pad_t = int(h * 0.12)
    pad_b = int(h * (0.35 + 0.9 * rng.random()))
    out = np.zeros((h + pad_t + pad_b, w + 2 * pad_x, 4), np.uint8)
    ox, oy = pad_x, pad_t

    if rng.random() < 0.30:                                   # backing board
        bx = int(w * (0.04 + 0.10 * rng.random()))
        c = col("grey", rng) if rng.random() < 0.6 else col("white", rng)
        cv2.rectangle(out, (ox - bx, oy - bx), (ox + w + bx, oy + h + bx),
                      (*c, 255), -1)

    if rng.random() < 0.80:                                   # pole
        pw = max(2, int(w * (0.05 + 0.06 * rng.random())))
        px = ox + w // 2 + int((rng.random() - 0.5) * w * 0.12)
        c = col("grey", rng)
        cv2.rectangle(out, (px - pw // 2, oy + h // 2),
                      (px + pw // 2, out.shape[0]), (*c, 255), -1)

    roi = out[oy:oy + h, ox:ox + w]
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    roi[:, :, :3] = (roi[:, :, :3] * (1 - a) +
                     rgba[:, :, :3] * a).astype(np.uint8)
    roi[:, :, 3] = np.maximum(roi[:, :, 3], rgba[:, :, 3])
    return out


def warp3d(rgba, rng, yaw=38, pitch=22, roll=14):
    """Perspective of a flat plate seen off-axis. Implemented as a homography
    between the plate's corners and their projection, which is exactly what
    a pinhole camera does to a plane."""
    h, w = rgba.shape[:2]
    ry = np.deg2rad((rng.random() * 2 - 1) * yaw)
    rp = np.deg2rad((rng.random() * 2 - 1) * pitch)
    rr = np.deg2rad((rng.random() * 2 - 1) * roll)
    f = max(h, w) * (1.4 + rng.random() * 1.6)
    pts = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0],
                    [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], np.float32)
    cy, sy = np.cos(ry), np.sin(ry)
    cp, sp = np.cos(rp), np.sin(rp)
    cr, sr = np.cos(rr), np.sin(rr)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    Rr = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], np.float32)
    P = pts @ (Rr @ Rp @ Ry).T
    P[:, 2] += f
    proj = np.stack([P[:, 0] * f / P[:, 2] + w / 2,
                     P[:, 1] * f / P[:, 2] + h / 2], 1).astype(np.float32)
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    x0, y0 = proj.min(0)
    proj = proj - [x0, y0]
    nw = int(np.ceil(proj[:, 0].max())) + 1
    nh = int(np.ceil(proj[:, 1].max())) + 1
    nw, nh = max(8, min(nw, 4 * w)), max(8, min(nh, 4 * h))
    M = cv2.getPerspectiveTransform(src, proj)
    return cv2.warpPerspective(rgba, M, (nw, nh), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0, 0, 0, 0))


# ===================================================================== #
#  WORLD EFFECTS, applied after the sign is in the frame                #
# ===================================================================== #
def light_and_weather(img, rng, night=None, sign_mask=None):
    f = img.astype(np.float32)
    h, w = f.shape[:2]
    night = (rng.random() < 0.18) if night is None else night

    # colour temperature
    t = (rng.random() * 2 - 1)
    f[:, :, 0] *= 1.0 + 0.13 * t
    f[:, :, 2] *= 1.0 - 0.13 * t

    if night:
        f *= 0.14 + 0.16 * rng.random()
        # headlight cone: brightest low and central
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cone = np.exp(-(((xx - w * 0.5) / (w * 0.55)) ** 2 +
                        ((yy - h * 0.85) / (h * 0.75)) ** 2))
        f *= (1.0 + 2.1 * cone[:, :, None])
        # a retroreflective sign throws the headlight straight back, so at
        # night it is the BRIGHTEST thing in frame. Darkening it like the
        # rest of the scene teaches the opposite of what happens.
        if sign_mask is not None:
            m = (sign_mask.astype(np.float32) / 255.0)[:, :, None]
            f = f * (1 - m) + np.clip(f * (2.6 + 2.5 * rng.random()),
                                      0, 255) * m
    else:
        g = 0.62 + rng.random() * 0.95
        f = 255.0 * np.power(np.clip(f / 255.0, 0, 1), g)
        f *= 0.62 + rng.random() * 0.85

    # shadow of something across part of the frame
    if rng.random() < 0.34 and not night:
        m = smooth_noise(rng, h, w, scale=2, octaves=2)
        m = (m > (0.45 + 0.2 * rng.random())).astype(np.float32)
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, w / 14))[:, :, None]
        f *= (1 - 0.55 * rng.random() * m)

    # sun glare / bloom
    if rng.random() < 0.22:
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        g = np.zeros((h, w), np.float32)
        cv2.circle(g, c, int(max(w, h) * (0.2 + 0.5 * rng.random())), 1.0, -1)
        g = cv2.GaussianBlur(g, (0, 0), max(2.0, w / 5))[:, :, None]
        f = f * (1 - 0.75 * g) + 255 * 0.75 * g

    # haze: lifts the black point and washes colour out
    if rng.random() < 0.26:
        k = 0.12 + 0.42 * rng.random()
        air = np.array([225, 222, 218], np.float32) + rng.integers(-18, 18, 3)
        f = f * (1 - k) + air[None, None, :] * k

    # rain streaks on the windscreen
    if rng.random() < 0.13:
        ov = np.zeros((h, w), np.float32)
        ang = rng.integers(-28, 28)
        for _ in range(int(rng.integers(12, 60))):
            x = int(rng.integers(0, w)); y = int(rng.integers(0, h))
            L = int(rng.integers(max(3, h // 10), max(6, h // 3)))
            cv2.line(ov, (x, y), (int(x + L * np.sin(np.deg2rad(ang))), y + L),
                     1.0, 1)
        ov = cv2.GaussianBlur(ov, (0, 0), 0.8)[:, :, None]
        f = f * (1 - 0.5 * ov) + 230 * 0.5 * ov

    # a droplet: locally magnified and blurred
    if rng.random() < 0.08:
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        r = int(max(3, min(w, h) * (0.10 + 0.22 * rng.random())))
        m = np.zeros((h, w), np.float32)
        cv2.circle(m, c, r, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), r * 0.25)[:, :, None]
        blur = cv2.GaussianBlur(f, (0, 0), max(1.2, r * 0.35))
        f = f * (1 - m) + blur * m
    return _clip(f)


def game_render(img, rng):
    """What a game engine does that a camera does not.

    Flat ambient light with no exposure drift, clean anti-aliased edges,
    no sensor grain, banded sky gradients, and a slightly oversaturated
    palette. A model trained only on camera-like degradation treats these
    as out of distribution, which is why game footage and real footage
    need to be in the same training set rather than two models."""
    f = img.astype(np.float32)
    f = (f - 128.0) * (1.05 + 0.25 * rng.random()) + 128.0      # punchy
    hsv = cv2.cvtColor(_clip(f), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= 1.05 + 0.35 * rng.random()                   # saturated
    f = cv2.cvtColor(_clip(hsv), cv2.COLOR_HSV2BGR).astype(np.float32)
    if rng.random() < 0.5:                                       # sharpening
        blur = cv2.GaussianBlur(f, (0, 0), 1.0)
        f = np.clip(f + 0.45 * (f - blur), 0, 255)
    if rng.random() < 0.45:                                      # colour bands
        step = int(rng.integers(6, 22))
        f = np.round(f / step) * step
    if rng.random() < 0.25:                                      # LOD mush
        k = float(rng.uniform(0.5, 1.4))
        f = cv2.GaussianBlur(f, (0, 0), k)
    if rng.random() < 0.3:                                       # faint grain
        f = f + rng.normal(0, 1.6, f.shape)
    out = _clip(f)
    if rng.random() < 0.35:
        out = jpeg(out, int(rng.integers(55, 96)))
    return out


def sensor(img, rng, small=False):
    f = img.astype(np.float32)
    h, w = f.shape[:2]
    if rng.random() < 0.75:
        s = rng.random() * (10.0 if small else 7.0) + 0.6
        f += rng.normal(0, s, f.shape)
    if rng.random() < 0.35:                      # chroma noise
        lab = cv2.cvtColor(_clip(f), cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[:, :, 1:] += rng.normal(0, 2.5 + 4 * rng.random(),
                                    lab[:, :, 1:].shape)
        f = cv2.cvtColor(_clip(lab), cv2.COLOR_LAB2BGR).astype(np.float32)
    out = _clip(f)
    if rng.random() < 0.6:
        out = jpeg(out, int(rng.integers(26, 93)))
    return out


def occlude(img, mask, rng):
    """Something in front of the sign: a branch, a pole, a passing vehicle.
    Capped so the label stays honest - a sign that is 70% hidden is not a
    labelled example of that sign, it is noise."""
    h, w = img.shape[:2]
    kind = rng.random()
    ov = img.copy()
    m = np.zeros((h, w), np.uint8)
    c = _rand_bgr(rng, 10, 110)
    if kind < 0.4:                                            # bar / pole
        if rng.random() < 0.5:
            x = int(rng.integers(0, w)); t = int(rng.integers(2, max(3, w // 5)))
            cv2.rectangle(m, (x, 0), (x + t, h), 255, -1)
        else:
            y = int(rng.integers(0, h)); t = int(rng.integers(2, max(3, h // 5)))
            cv2.rectangle(m, (0, y), (w, y + t), 255, -1)
    elif kind < 0.75:                                         # leaves
        for _ in range(int(rng.integers(2, 7))):
            cv2.circle(m, (int(rng.integers(0, w)), int(rng.integers(0, h))),
                       int(rng.integers(max(2, w // 12), max(4, w // 5))),
                       255, -1)
        c = (int(rng.integers(20, 60)), int(rng.integers(60, 130)),
             int(rng.integers(15, 60)))
    else:                                                     # corner block
        x0 = 0 if rng.random() < 0.5 else w // 2
        y0 = 0 if rng.random() < 0.5 else h // 2
        cv2.rectangle(m, (x0, y0), (x0 + w // 2, y0 + h // 2), 255, -1)
    if mask is not None and (m > 0).sum() > 0:
        hid = ((m > 0) & (mask > 127)).sum() / max(1, (mask > 127).sum())
        if hid > 0.42:
            return img
    ov[m > 0] = c
    return ov


# ===================================================================== #
#  TRAINING CROPS                                                       #
# ===================================================================== #
def paste(bg, rgba, cx, cy, size):
    """Place an RGBA onto a BGR background centred at (cx,cy) with its long
    side `size`. Returns the alpha mask actually written."""
    h, w = rgba.shape[:2]
    k = size / max(h, w)
    nw, nh = max(2, int(w * k)), max(2, int(h * k))
    r = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA
                   if k < 1 else cv2.INTER_LINEAR)
    H, W = bg.shape[:2]
    x0, y0 = int(cx - nw / 2), int(cy - nh / 2)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x0 + nw - sx0), min(H, y0 + nh - sy0)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((H, W), np.uint8)
    sub = r[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    a = sub[:, :, 3:4].astype(np.float32) / 255.0
    roi = bg[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + sub[:, :, :3] * a).astype(np.uint8)
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = sub[:, :, 3]
    return full


_SEAWOODS = None


def seawoods_pool():
    """The BeamNG map's own sign textures, keyed by class."""
    global _SEAWOODS
    if _SEAWOODS is None:
        d = {}
        try:
            for cls, val, img in RD.seawoods_faces():
                d.setdefault(cls, []).append((val, img))
        except Exception:
            d = {}
        _SEAWOODS = d
    return _SEAWOODS


GAME_PROB = 0.28


def make_positive(name, rng, region=None, out=CROP, game=None):
    """One training crop of one sign, framed the way the proposal stage
    frames it: the sign plus a little context, jittered."""
    game = (rng.random() < GAME_PROB) if game is None else game
    sw = seawoods_pool().get(name)
    if sw and rng.random() < (0.55 if game else 0.18):
        # the exact texture the project's own BeamNG map renders
        val, img = sw[int(rng.integers(len(sw)))]
        face = img.copy()
        meta = {"name": name, "region": "IN", "plate": "seawoods",
                "value": val}
    else:
        face, meta = SG.render_any(name, rng, region=region)
    if not game:
        face = age_face(face, rng)
    elif rng.random() < 0.25:
        face = age_face(face, rng)       # game signs are clean, mostly
    if rng.random() < (0.55 if game else 0.72):
        face = mount(face, rng)
    face = warp3d(face, rng)

    # how big the sign is in the source frame, BEFORE being resampled to
    # `out`. Small values are the whole difficulty of the task.
    px = int(np.exp(rng.uniform(np.log(15), np.log(135))))
    pad = 0.08 + 0.26 * rng.random()
    canvas = int(px * (1 + 2 * pad))
    canvas = max(out // 2, canvas)
    bg = background(rng, canvas, canvas)
    jx = (rng.random() - 0.5) * 0.18 * canvas
    jy = (rng.random() - 0.5) * 0.18 * canvas
    mask = paste(bg, face, canvas / 2 + jx, canvas / 2 + jy, px)

    if rng.random() < 0.22:
        bg = occlude(bg, mask, rng)

    if game:
        bg = game_render(bg, rng)
        if rng.random() < 0.35:
            bg = motion_blur(bg, int(rng.integers(2, max(3, px // 8))),
                             float(rng.integers(0, 180)))
        crop = cv2.resize(bg, (out, out), interpolation=cv2.INTER_AREA)
    else:
        bg = light_and_weather(bg, rng, sign_mask=mask)
        if rng.random() < 0.55:
            bg = motion_blur(bg, int(rng.integers(2, max(3, px // 6))),
                             float(rng.integers(0, 180)))
        if rng.random() < 0.30:
            bg = cv2.GaussianBlur(bg, (0, 0), 0.4 + rng.random() * (px / 40.0))
        crop = cv2.resize(bg, (out, out), interpolation=cv2.INTER_AREA)
        crop = sensor(crop, rng, small=px < 34)
    meta = dict(meta); meta["game"] = bool(game)
    return crop, meta, px


REAL_NEG_PROB = 0.55


def make_negative(rng, kind=None, out=CROP, allow_real=True):
    """A crop of something that is NOT a sign but that a colour-and-shape
    proposal stage will hand to the classifier anyway.

    Where real footage is available, most of these are taken from it - the
    actual output of the proposal stage on real Indian roads, minus
    anything overlapping a labelled sign. Nothing invented matches the junk
    a real road produces."""
    if allow_real and rng.random() < REAL_NEG_PROB:
        im = RD.random_neg(rng, out=out)
        if im is not None and im.size:
            if rng.random() < 0.3:
                im = motion_blur(im, int(rng.integers(2, 7)),
                                 float(rng.integers(0, 180)))
            return im, "background"
    kind = kind or str(rng.choice(SG.NEGATIVE))
    c = max(out, int(rng.integers(out, 150)))
    img = background(rng, c, c)
    cx, cy = c / 2 + (rng.random() - .5) * c * .2, c / 2 + (rng.random() - .5) * c * .2
    R = int(c * (0.22 + 0.42 * rng.random()))

    if kind == "nx_tail_light":
        base = np.full((c, c, 3), 0, np.uint8); base[:] = _rand_bgr(rng, 10, 70)
        img = base
        for dx in ((-1, 1) if rng.random() < 0.6 else (0,)):
            cv2.ellipse(img, (int(cx + dx * c * 0.26), int(cy)),
                        (int(R * 0.55), int(R * 0.33)), 0, 0, 360,
                        (int(rng.integers(20, 70)), int(rng.integers(20, 70)),
                         int(rng.integers(170, 255))), -1)
    elif kind == "nx_number_plate":
        cv2.rectangle(img, (int(cx - R), int(cy - R * 0.32)),
                      (int(cx + R), int(cy + R * 0.32)),
                      (240, 242, 240) if rng.random() < .6 else (40, 190, 230), -1)
        txt = "".join(str(int(d)) for d in rng.integers(0, 10, 4))
        cv2.putText(img, "MH " + txt, (int(cx - R * 0.9), int(cy + R * 0.18)),
                    cv2.FONT_HERSHEY_SIMPLEX, R / 70.0, (20, 20, 20),
                    max(1, R // 22), cv2.LINE_AA)
    elif kind == "nx_shop_round":
        cv2.circle(img, (int(cx), int(cy)), R,
                   tuple(float(v) for v in _rand_bgr(rng, 20, 250)), -1)
        if rng.random() < 0.6:
            cv2.circle(img, (int(cx), int(cy)), int(R * 0.7),
                       tuple(float(v) for v in _rand_bgr(rng, 20, 250)), -1)
    elif kind == "nx_clock":
        cv2.circle(img, (int(cx), int(cy)), R, (245, 245, 245), -1)
        cv2.circle(img, (int(cx), int(cy)), R, (30, 30, 30), max(1, R // 10))
        for a in (rng.random() * 6.28, rng.random() * 6.28):
            cv2.line(img, (int(cx), int(cy)),
                     (int(cx + R * .7 * np.cos(a)), int(cy + R * .7 * np.sin(a))),
                     (30, 30, 30), max(1, R // 12))
    elif kind == "nx_cone":
        cv2.fillPoly(img, [np.array([[int(cx), int(cy - R)],
                                     [int(cx + R * .7), int(cy + R)],
                                     [int(cx - R * .7), int(cy + R)]], np.int32)],
                     (30, 110, 235))
        cv2.rectangle(img, (int(cx - R * .4), int(cy - R * .1)),
                      (int(cx + R * .4), int(cy + R * .2)), (245, 245, 245), -1)
    elif kind == "nx_barrel":
        cv2.rectangle(img, (int(cx - R * .6), int(cy - R)),
                      (int(cx + R * .6), int(cy + R)), (30, 115, 240), -1)
        for i in (-0.5, 0.1):
            cv2.rectangle(img, (int(cx - R * .6), int(cy + i * R)),
                          (int(cx + R * .6), int(cy + (i + .22) * R)),
                          (245, 245, 245), -1)
    elif kind == "nx_road_marking":
        img = bg_road(rng, c, c)
        cv2.line(img, (int(rng.integers(0, c)), 0),
                 (int(rng.integers(0, c)), c), (238, 238, 238),
                 max(2, int(R * 0.35)))
    elif kind == "nx_foliage":
        img = bg_foliage(rng, c, c)
    elif kind == "nx_window":
        cv2.rectangle(img, (int(cx - R), int(cy - R)), (int(cx + R), int(cy + R)),
                      tuple(float(v) for v in _rand_bgr(rng, 10, 90)), -1)
        cv2.rectangle(img, (int(cx - R), int(cy - R)), (int(cx + R), int(cy + R)),
                      (235, 235, 235), max(1, R // 8))
    elif kind == "nx_wheel":
        cv2.circle(img, (int(cx), int(cy)), R, (25, 25, 28), -1)
        cv2.circle(img, (int(cx), int(cy)), int(R * .55),
                   (165, 168, 172), -1)
    elif kind == "nx_signal_housing":
        cv2.rectangle(img, (int(cx - R * .45), int(cy - R)),
                      (int(cx + R * .45), int(cy + R)), (28, 30, 30), -1)
        for i in range(3):
            cv2.circle(img, (int(cx), int(cy - R * .6 + i * R * .6)),
                       int(R * .22), (55, 58, 58), -1)
    elif kind == "nx_text_board":
        cv2.rectangle(img, (int(cx - R), int(cy - R * .6)),
                      (int(cx + R), int(cy + R * .6)),
                      tuple(float(v) for v in _rand_bgr(rng, 150, 255)), -1)
        for j in range(int(rng.integers(1, 4))):
            cv2.rectangle(img, (int(cx - R * .8), int(cy - R * .4 + j * R * .35)),
                          (int(cx + R * .8), int(cy - R * .2 + j * R * .35)),
                          (40, 40, 40), -1)
    elif kind == "nx_person":
        cv2.circle(img, (int(cx), int(cy - R * .6)), int(R * .25),
                   tuple(float(v) for v in _rand_bgr(rng, 60, 200)), -1)
        cv2.rectangle(img, (int(cx - R * .3), int(cy - R * .3)),
                      (int(cx + R * .3), int(cy + R)),
                      tuple(float(v) for v in _rand_bgr(rng, 20, 220)), -1)
    elif kind == "nx_flat":
        img[:] = _rand_bgr(rng, 0, 255)
    else:                                                     # nx_billboard
        cv2.rectangle(img, (int(cx - R), int(cy - R * .65)),
                      (int(cx + R), int(cy + R * .65)),
                      tuple(float(v) for v in _rand_bgr(rng, 30, 250)), -1)
        for _ in range(int(rng.integers(1, 5))):
            cv2.rectangle(img,
                          (int(cx - R + rng.random() * R), int(cy - R * .5 + rng.random() * R)),
                          (int(cx - R * .2 + rng.random() * R), int(cy - R * .2 + rng.random() * R)),
                          tuple(float(v) for v in _rand_bgr(rng, 0, 255)), -1)

    img = light_and_weather(img, rng)
    if rng.random() < 0.45:
        img = motion_blur(img, int(rng.integers(2, 9)), float(rng.integers(0, 180)))
    crop = cv2.resize(img, (out, out), interpolation=cv2.INTER_AREA)
    return sensor(crop, rng, small=True), kind


# ===================================================================== #
#  SPEED-SIGN INTERIORS, for the digit head                             #
# ===================================================================== #
def make_speed_interior(rng, out=48, value=None, region=None):
    """The inside of a speed roundel, framed on the digits alone.

    Every speed roundel is the same ring; the number is the whole of the
    difference between 30 and 50, and at 64 px with the ring in frame those
    digits occupy too few pixels to read. The previous build had this exact
    insight and solved it with a 7-way classifier over the values it had
    seen. A per-digit reader instead can return a value it was never
    trained on, which matters because India posts 15, 25 and 65 and Europe
    posts 130."""
    region = region or str(rng.choice(["IN", "EU", "US"], p=[0.55, 0.27, 0.18]))
    value = value if value is not None else SG.speed_value(region, rng)
    face, _ = SG.render("speed_limit", rng=rng, region=region, value=value)
    face = age_face(face, rng)
    face = warp3d(face, rng, yaw=26, pitch=16, roll=9)
    px = int(np.exp(rng.uniform(np.log(26), np.log(130))))
    canvas = int(px * 1.12)
    bg = background(rng, canvas, canvas)
    paste(bg, face, canvas / 2, canvas / 2, px)
    # crop to the interior, the way inner() does at run time
    k = 0.30 if region != "US" else 0.12
    a = int(canvas * k)
    inner = bg[a:canvas - a, a:canvas - a]
    if inner.size == 0:
        inner = bg
    inner = light_and_weather(inner, rng)
    if rng.random() < 0.5:
        inner = motion_blur(inner, int(rng.integers(2, 7)),
                            float(rng.integers(0, 180)))
    crop = cv2.resize(inner, (out, out), interpolation=cv2.INTER_AREA)
    return sensor(crop, rng, small=True), value


if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(0)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    tiles = []
    for i in range(n * 6):
        if i % 6 < 4:
            c, meta, px = make_positive(str(rng.choice(SG.NAMES)), rng)
            lab = f"{meta['name'][:13]} {px}px"
        else:
            c, k = make_negative(rng)
            lab = k[3:][:14]
        t = cv2.resize(c, (96, 96), interpolation=cv2.INTER_NEAREST)
        t = cv2.copyMakeBorder(t, 0, 16, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(t, lab, (2, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.28,
                    (200, 200, 200), 1, cv2.LINE_AA)
        tiles.append(t)
    rows = [np.hstack(tiles[i:i + 12]) for i in range(0, len(tiles) - 11, 12)]
    cv2.imwrite("out/aug_sheet.png", np.vstack(rows))
    print(f"out/aug_sheet.png  ({len(tiles)} crops)")
