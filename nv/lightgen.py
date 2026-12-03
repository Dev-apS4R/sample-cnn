"""
lightgen - synthetic traffic signal heads, for training the state reader.

Why a dedicated model rather than another sign class: a signal is not a
plate. It is a dark housing containing two or three lamps of which exactly
one is usually lit, and the thing that must be read is WHICH one - a
question with no counterpart anywhere in the sign vocabulary. The
proposal geometry is different too (find the lamp, then the housing around
it), so the crop a classifier sees is framed differently.

The failure this exists to prevent is specific and it is the reason the
previous module could not be trusted on real footage: it called any bright
round red blob in the upper two thirds of the frame a red light. On a real
road the commonest bright round red blob is a brake light, and the second
commonest is a shop sign. Both are therefore generated here, in quantity,
as negatives - together with the thing that actually distinguishes a
signal, which is the DARK HOUSING and the UNLIT LAMPS beside the lit one.

Indian specifics that are not optional:
  * countdown timers next to or below the head are extremely common, and a
    model that has never seen one reads the timer's digits as a lamp
  * many heads are mounted with a yellow or white backing board
  * amber-flashing-only operation at night and at uncontrolled junctions
  * horizontal heads exist alongside vertical ones
"""
import cv2
import numpy as np

from . import scenegen as SX

CLASSES = ["not_light", "red", "amber", "green", "red_amber", "off",
           "green_arrow_left", "green_arrow_right", "green_arrow_ahead",
           "red_arrow", "amber_flash"]
IDX = {c: i for i, c in enumerate(CLASSES)}
CROP = 48

LAMP_BGR = {
    "red": (44, 44, 238), "amber": (28, 168, 246), "green": (96, 224, 92),
}
STATE_LAMPS = {
    "red": [("red", 0)], "amber": [("amber", 1)], "green": [("green", 2)],
    "red_amber": [("red", 0), ("amber", 1)], "off": [],
    "amber_flash": [("amber", 1)],
    "green_arrow_left": [("green", 2)], "green_arrow_right": [("green", 2)],
    "green_arrow_ahead": [("green", 2)], "red_arrow": [("red", 0)],
}


def _lamp(img, cx, cy, r, bgr, rng, arrow=None):
    """A lit lamp blooms: a clipped near-white core, the hue in the ring
    around it, and a halo outside the glass. A flat disc of pure colour is
    not what a camera records and a model trained on one keys on the wrong
    thing."""
    halo = np.zeros(img.shape[:2], np.float32)
    cv2.circle(halo, (int(cx), int(cy)), int(r * 2.1), 1.0, -1)
    halo = cv2.GaussianBlur(halo, (0, 0), r * 0.85)[:, :, None]
    base = np.array(bgr, np.float32)[None, None, :]
    img[:] = np.clip(img.astype(np.float32) * (1 - 0.55 * halo) +
                     base * 0.55 * halo, 0, 255).astype(np.uint8)
    cv2.circle(img, (int(cx), int(cy)), max(1, int(r)),
               tuple(float(v) for v in bgr), -1, cv2.LINE_AA)
    if arrow:
        a = np.zeros(img.shape[:2], np.uint8)
        t = max(1, int(r * 0.33))
        if arrow == "ahead":
            cv2.line(a, (int(cx), int(cy + r * .6)), (int(cx), int(cy - r * .3)),
                     255, t)
            cv2.fillPoly(a, [np.array([[int(cx), int(cy - r * .75)],
                                       [int(cx - r * .45), int(cy - r * .2)],
                                       [int(cx + r * .45), int(cy - r * .2)]],
                                      np.int32)], 255)
        else:
            s = -1 if arrow == "left" else 1
            cv2.line(a, (int(cx - s * r * .55), int(cy)),
                     (int(cx + s * r * .25), int(cy)), 255, t)
            cv2.fillPoly(a, [np.array(
                [[int(cx + s * r * .7), int(cy)],
                 [int(cx + s * r * .15), int(cy - r * .45)],
                 [int(cx + s * r * .15), int(cy + r * .45)]], np.int32)], 255)
        # the arrow is the LIT part; the rest of the lens is dark
        m = (a > 0)
        dark = img.copy()
        cv2.circle(dark, (int(cx), int(cy)), max(1, int(r)), (18, 18, 20), -1)
        img[:] = np.where(m[:, :, None], img, dark)
    if rng.random() < 0.5:                          # clipped core
        cv2.circle(img, (int(cx), int(cy)), max(1, int(r * 0.42)),
                   (235, 240, 245), -1, cv2.LINE_AA)


def head(rng, state, horizontal=False, lamps=3):
    """Render one signal head, large, on transparent background."""
    r = 26
    gap = int(r * (2.25 + 0.6 * rng.random()))
    pad = int(r * (0.75 + 0.5 * rng.random()))
    if horizontal:
        W = pad * 2 + gap * (lamps - 1) + 2 * r
        H = pad * 2 + 2 * r
    else:
        W = pad * 2 + 2 * r
        H = pad * 2 + gap * (lamps - 1) + 2 * r
    img = np.zeros((H, W, 4), np.uint8)
    body = int(rng.integers(14, 52))
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (body, body, body + 2, 255), -1)
    if rng.random() < 0.28:                          # yellow backing board
        bw = int(r * 0.7)
        big = np.zeros((H + 2 * bw, W + 2 * bw, 4), np.uint8)
        c = ((30, 200, 240, 255) if rng.random() < 0.6
             else (238, 240, 240, 255))
        cv2.rectangle(big, (0, 0), (big.shape[1] - 1, big.shape[0] - 1), c, -1)
        big[bw:bw + H, bw:bw + W] = img
        img = big
        pad += bw
        H, W = img.shape[:2]

    pos = []
    for i in range(lamps):
        if horizontal:
            pos.append((pad + r + i * gap, H // 2))
        else:
            pos.append((W // 2, pad + r + i * gap))
    for cx, cy in pos:                               # unlit lenses
        cv2.circle(img, (cx, cy), r, (20, 21, 22, 255), -1, cv2.LINE_AA)
        if rng.random() < 0.5:                       # visor / hood
            cv2.ellipse(img, (cx, cy - int(r * 0.25)),
                        (int(r * 1.22), int(r * 0.95)), 0, 190, 350,
                        (10, 10, 11, 255), max(2, r // 4), cv2.LINE_AA)

    for colour, slot in STATE_LAMPS.get(state, []):
        if slot >= lamps:
            slot = lamps - 1
        cx, cy = pos[slot]
        arrow = None
        if state.startswith("green_arrow"):
            arrow = state.rsplit("_", 1)[1]
        elif state == "red_arrow":
            arrow = "left" if rng.random() < 0.5 else "right"
        rgb = img[:, :, :3].copy()
        _lamp(rgb, cx, cy, r, LAMP_BGR[colour], rng, arrow=arrow)
        img[:, :, :3] = rgb

    if rng.random() < 0.30:                          # countdown timer
        th = int(r * 1.5)
        tw = int(r * 1.6)
        big = np.zeros((H + (0 if horizontal else th + 6), W + (tw + 6 if horizontal else 0), 4), np.uint8)
        big[:H, :W] = img
        if horizontal:
            x0, y0 = W + 4, (H - th) // 2
        else:
            x0, y0 = (W - tw) // 2, H + 4
        cv2.rectangle(big, (x0, y0), (x0 + tw, y0 + th), (16, 16, 18, 255), -1)
        cv2.putText(big, f"{int(rng.integers(1, 99)):02d}",
                    (x0 + 2, y0 + th - int(th * 0.2)),
                    cv2.FONT_HERSHEY_SIMPLEX, th / 42.0,
                    (40, 180, 250, 255) if rng.random() < .5 else (60, 240, 90, 255),
                    max(1, th // 14), cv2.LINE_AA)
        img = big
    return img


def make_positive(rng, state=None, out=CROP):
    state = state or str(rng.choice([c for c in CLASSES if c != "not_light"],
                                    p=[0.26, 0.10, 0.26, 0.04, 0.05, 0.07,
                                       0.07, 0.04, 0.05, 0.06]))
    horiz = rng.random() < 0.18
    lamps = int(rng.choice([3, 3, 3, 2]))
    h = head(rng, state, horizontal=horiz, lamps=lamps)
    h = SX.warp3d(h, rng, yaw=22, pitch=14, roll=8)
    px = int(np.exp(rng.uniform(np.log(16), np.log(130))))
    canvas = int(px * (1.12 + 0.45 * rng.random()))
    canvas = max(out, canvas)
    bg = SX.background(rng, canvas, canvas)
    jx = (rng.random() - .5) * .16 * canvas
    jy = (rng.random() - .5) * .16 * canvas
    SX.paste(bg, h, canvas / 2 + jx, canvas / 2 + jy, px)
    # a lit lamp is a light SOURCE, so the night rule that brightens a
    # retroreflective sign does not apply - the head stays dark and only
    # the lamp glows, which is already baked into the rendering.
    bg = SX.light_and_weather(bg, rng, sign_mask=None)
    if rng.random() < 0.5:
        bg = SX.motion_blur(bg, int(rng.integers(2, 8)),
                            float(rng.integers(0, 180)))
    crop = cv2.resize(bg, (out, out), interpolation=cv2.INTER_AREA)
    return SX.sensor(crop, rng, small=px < 34), state


def make_negative(rng, out=CROP):
    """The things that actually get proposed as lamps on real footage."""
    kind = rng.random()
    c = max(out, int(rng.integers(out, 140)))
    img = SX.background(rng, c, c)
    cx, cy = c / 2, c / 2
    R = int(c * (0.14 + 0.26 * rng.random()))
    if kind < 0.30:                                   # brake / tail lights
        body = np.full((c, c, 3), 0, np.uint8)
        body[:] = SX._rand_bgr(rng, 20, 220)
        img = body
        sep = int(R * (2.2 + 2.5 * rng.random()))
        for dx in (-sep // 2, sep // 2):
            cv2.ellipse(img, (int(cx + dx), int(cy)),
                        (int(R * (0.8 + .6 * rng.random())), int(R * 0.5)),
                        0, 0, 360, (30, 34, int(rng.integers(190, 255))), -1)
            if rng.random() < 0.4:
                cv2.circle(img, (int(cx + dx), int(cy)), int(R * 0.3),
                           (210, 215, 240), -1)
    elif kind < 0.46:                                 # indicator / hazard
        cv2.circle(img, (int(cx), int(cy)), R, (30, 165, 245), -1)
    elif kind < 0.60:                                 # street lamp / sun
        g = np.zeros((c, c), np.float32)
        cv2.circle(g, (int(cx), int(cy)), R, 1.0, -1)
        g = cv2.GaussianBlur(g, (0, 0), R * 0.7)[:, :, None]
        warm = np.array([180, 215, 250], np.float32)
        img = np.clip(img * (1 - g) + warm * g * 255 / 255, 0, 255).astype(np.uint8)
    elif kind < 0.74:                                 # round shop sign / neon
        cv2.circle(img, (int(cx), int(cy)), R,
                   tuple(float(v) for v in SX._rand_bgr(rng, 20, 255)), -1)
    elif kind < 0.86:                                 # dark housing, all out
        cv2.rectangle(img, (int(cx - R * .5), int(cy - R * 1.5)),
                      (int(cx + R * .5), int(cy + R * 1.5)), (22, 23, 24), -1)
        for i in (-1, 0, 1):
            cv2.circle(img, (int(cx), int(cy + i * R)), int(R * 0.38),
                       (34, 35, 36), -1)
    else:                                             # reflection on wet road
        img = SX.bg_road(rng, c, c)
        cv2.ellipse(img, (int(cx), int(cy)), (int(R * .5), int(R * 1.6)),
                    0, 0, 360, (40, 40, 220), -1)
        img = cv2.GaussianBlur(img, (0, 0), R * 0.3)
    img = SX.light_and_weather(img, rng)
    if rng.random() < 0.45:
        img = SX.motion_blur(img, int(rng.integers(2, 8)),
                             float(rng.integers(0, 180)))
    crop = cv2.resize(img, (out, out), interpolation=cv2.INTER_AREA)
    return SX.sensor(crop, rng, small=True), "not_light"


if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(0)
    tiles = []
    for i in range(72):
        if i % 3 < 2:
            im, st = make_positive(rng)
        else:
            im, st = make_negative(rng)
        t = cv2.resize(im, (84, 84), interpolation=cv2.INTER_NEAREST)
        t = cv2.copyMakeBorder(t, 0, 15, 0, 0, cv2.BORDER_CONSTANT,
                               value=(18, 18, 18))
        cv2.putText(t, st[:15], (2, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.26,
                    (200, 200, 200), 1, cv2.LINE_AA)
        tiles.append(t)
    rows = [np.hstack(tiles[i:i + 12]) for i in range(0, 72, 12)]
    cv2.imwrite("out/light_sheet.png", np.vstack(rows))
    print("out/light_sheet.png")
