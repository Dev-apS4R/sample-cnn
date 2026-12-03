"""
palette - the colours real road signs are actually printed in.

These are not "red" and "blue" picked by eye. Sign colours are specified by
standard, and the standards differ enough to matter: Indian IRC/MoRTH
cautionary signs are white-filled triangles with a red border, European
Vienna-Convention ones are the same shape but often a deeper red, and US
MUTCD warnings are a yellow diamond with no red anywhere. A classifier that
learns one country's exact hue and nothing else will fail on the other two,
so every colour here is also given a tolerance that the data synthesiser
samples inside. That jitter is the point: it is what stops the network
keying on an exact RGB triple that no real camera ever returns.

Values are BGR, because everything downstream is OpenCV.
Sources: IRC:67 / MoRTH (India), Vienna Convention Annex (Europe),
MUTCD Table 1A-1 retroreflective sheeting colours (US).
"""
import numpy as np

# ---------------------------------------------------------------- base
# (B, G, R)
SIGN_RED      = (36, 28, 196)    # MUTCD red / IRC red border
SIGN_RED_EU   = (40, 36, 178)    # Vienna red, a touch darker and browner
SIGN_BLUE     = (150, 62, 24)    # mandatory blue disc
SIGN_BLUE_EU  = (142, 70, 30)
SIGN_YELLOW   = (30, 196, 236)   # MUTCD warning yellow
SIGN_AMBER    = (24, 170, 232)   # Indian cautionary amber variant
SIGN_WHITE    = (244, 246, 246)
SIGN_BLACK    = (26, 26, 26)
SIGN_GREEN    = (84, 124, 40)    # informatory green
SIGN_ORANGE   = (24, 112, 232)   # US work-zone orange
SIGN_BROWN    = (54, 78, 110)
GREY_POLE     = (118, 120, 122)
GREY_PLATE    = (158, 160, 162)  # the unpainted backing plate

# How far each may be jittered when a sample is generated. Red is allowed to
# wander furthest because a faded, sun-bleached red roundel is extremely
# common on Indian roads and a model that has never seen one will miss it.
JITTER = {
    "red":    (26, 18, 30),
    "blue":   (24, 22, 18),
    "yellow": (18, 24, 26),
    "white":  (16, 16, 16),
    "black":  (14, 14, 14),
    "green":  (18, 20, 16),
    "orange": (16, 20, 24),
}

FAMILY = {
    "red": SIGN_RED, "red_eu": SIGN_RED_EU, "blue": SIGN_BLUE,
    "blue_eu": SIGN_BLUE_EU, "yellow": SIGN_YELLOW, "amber": SIGN_AMBER,
    "white": SIGN_WHITE, "black": SIGN_BLACK, "green": SIGN_GREEN,
    "orange": SIGN_ORANGE, "brown": SIGN_BROWN, "grey": GREY_PLATE,
}


def col(name, rng=None, amount=1.0):
    """A sign colour, optionally jittered. `name` may be a family name or an
    explicit BGR tuple, so callers can pass either without branching."""
    if isinstance(name, (tuple, list, np.ndarray)):
        base = tuple(int(c) for c in name[:3])
        j = (14, 14, 14)
    else:
        base = FAMILY[name]
        j = JITTER.get(name.split("_")[0], (14, 14, 14))
    if rng is None or amount <= 0:
        return base
    out = []
    for c, jj in zip(base, j):
        out.append(int(np.clip(c + rng.integers(-jj, jj + 1) * amount, 0, 255)))
    return tuple(out)


# --------------------------------------------------------------- lamps
# Traffic-light lamp colours as a CAMERA sees them, which is not the same as
# the lamp's nominal colour: a lit lamp blooms toward white in the middle and
# clips, so the usable signal is in the ring around the core. Measured
# ranges, in HSV, from dash-cam footage characteristics.
LAMP = {
    "red":   {"bgr": (40, 40, 230), "hsv": ((0, 110, 110), (12, 255, 255)),
              "hsv2": ((168, 110, 110), (180, 255, 255))},
    "amber": {"bgr": (30, 170, 245), "hsv": ((13, 120, 130), (32, 255, 255))},
    "green": {"bgr": (90, 220, 70), "hsv": ((40, 70, 110), (92, 255, 255))},
}
