"""
lights - finds traffic signal heads and reads their state over a drive.

The old module asked one question: is there a bright round red blob in the
upper part of the frame. On real footage the answer is yes almost always,
and it is almost never a traffic light - it is a brake light, a shop sign,
a reflection in a wet road. So this asks three questions instead, in order
of cost:

  1  is there a lit lamp here      colour ratio, roundness, size band
  2  is it in a HOUSING            the lamp of a signal sits in a dark,
                                   desaturated box with unlit lenses above
                                   or below it. A brake light sits on a car
                                   body, which is neither dark nor
                                   desaturated in general. This single test
                                   is what separates the two cases, and it
                                   is geometric, not chromatic, so it does
                                   not care what colour the lamp is.
  3  what does the network say     LightNet, trained on synthetic heads AND
                                   on brake lights, shop signs, street
                                   lamps and wet-road reflections as
                                   explicit negatives

Then the head is TRACKED. A single frame's reading is never acted on: a
state has to hold across several frames before it is believed, because one
misread frame at a junction is the difference between a clean drive and a
false accusation of running a red light.
"""
import cv2
import numpy as np

from . import lightgen as LG

ROI_TOP = 0.76          # lamps below this are almost always vehicle lights
MIN_R = 2.0
MAX_R_FRAC = 0.055      # of frame height
ROUND_MIN = 0.52
HOUSING_MIN = 0.26      # fraction of the housing box that must be dark
                        # and desaturated
MAX_HEADS = 3           # per frame; bounds the forward passes
CONF_MIN = 0.55
HOLD = 3                # frames a state must persist before it is believed


def lamp_masks(bgr):
    """Lit lamps, by opponent-colour ratio plus a brightness floor.

    The green threshold is stricter than the red one on purpose. Sunlit
    foliage is green, saturated and bright, and it is everywhere beside a
    road: measured on one clip, a loose green rule produced lamp candidates
    in 90% of frames, nearly all of them leaves. A lit green lamp is far
    more saturated in green than a leaf is, so the ratio bar is raised
    rather than the brightness bar - raising brightness would lose a green
    lamp seen against a bright sky."""
    f = bgr.astype(np.float32) + 1.0
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    tot = b + g + r
    v = f.max(axis=2)
    bright = v > 130
    red = (((r - np.maximum(g, b)) / tot > 0.105) & bright)
    # Amber must have GREEN clearly above BLUE. Without that clause a pure
    # red lamp satisfies the amber ratio as well - (r+g-2b) is large for red
    # too - and since red is then masked by "red and not amber", every red
    # light was reported as amber. What separates orange from red is the
    # green channel, not the blue one.
    amber = (((r + g - 2 * b) / tot > 0.185) & ((r - g) / tot > 0.015)
             & ((g - b) / tot > 0.055) & bright)
    green = (((g - np.maximum(r, b)) / tot > 0.105) & bright)
    return {"red": (red & ~amber).astype(np.uint8) * 255,
            "amber": amber.astype(np.uint8) * 255,
            "green": green.astype(np.uint8) * 255}


def _is_peak(v, cx, cy, r, margin=30.0):
    """A lit lamp is a local brightness PEAK: its core is much brighter than
    a ring just outside the glass. A green leaf is not - it is as bright as
    the leaves around it. This one test does most of the work of telling a
    lamp from foliage, and it is achromatic, so it costs nothing per
    colour."""
    h, w = v.shape[:2]
    y0, y1 = int(max(0, cy - 2.6 * r)), int(min(h, cy + 2.6 * r + 1))
    x0, x1 = int(max(0, cx - 2.6 * r)), int(min(w, cx + 2.6 * r + 1))
    if y1 - y0 < 3 or x1 - x0 < 3:
        return False, 0.0
    patch = v[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(yy - cy, xx - cx)
    core = d <= max(1.0, r * 0.75)
    ring = (d >= r * 1.45) & (d <= r * 2.5)
    if core.sum() < 2 or ring.sum() < 6:
        return False, 0.0
    diff = float(patch[core].mean() - patch[ring].mean())
    return diff > margin, diff


def find_lamps(bgr, roi_top=ROI_TOP):
    h, w = bgr.shape[:2]
    lim = int(h * roi_top)
    out = []
    maxr = max(4.0, h * MAX_R_FRAC)
    vmap = bgr[:lim].astype(np.float32).max(axis=2)
    for name, m in lamp_masks(bgr[:lim]).items():
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.contourArea(c)
            if a < 6:
                continue
            (x, y), r = cv2.minEnclosingCircle(c)
            if r < MIN_R or r > maxr:
                continue
            if a / (np.pi * r * r + 1e-6) < ROUND_MIN:
                continue
            ok, diff = _is_peak(vmap, x, y, r)
            if not ok:
                continue
            out.append({"colour": name, "c": (float(x), float(y)),
                        "r": float(r), "area": float(a), "peak": diff})
    return out


def housing_score(bgr, lamp):
    """How much like a signal housing the lamp's surroundings are.

    Returns (score, best_box, orientation). The score is the darkness and
    desaturation of the box relative to the lamp itself, so it is
    exposure-relative and does not need a calibrated threshold."""
    h, w = bgr.shape[:2]
    cx, cy = lamp["c"]
    r = lamp["r"]
    hsv = None
    best = (-1.0, None, None)
    for orient in ("v", "h"):
        for slot in (0, 1, 2):
            if orient == "v":
                x0 = cx - 1.55 * r
                x1 = cx + 1.55 * r
                y0 = cy - (0.9 + 2.55 * slot) * r
                y1 = y0 + 7.0 * r
            else:
                y0 = cy - 1.55 * r
                y1 = cy + 1.55 * r
                x0 = cx - (0.9 + 2.55 * slot) * r
                x1 = x0 + 7.0 * r
            X0, Y0 = int(max(0, x0)), int(max(0, y0))
            X1, Y1 = int(min(w, x1)), int(min(h, y1))
            if X1 - X0 < 4 or Y1 - Y0 < 4:
                continue
            box = bgr[Y0:Y1, X0:X1]
            if box.size == 0:
                continue
            if hsv is None:
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hb = hsv[Y0:Y1, X0:X1]
            lamp_v = float(np.percentile(hb[:, :, 2], 97))
            # pixels that are dark AND grey: the housing
            dark = ((hb[:, :, 2] < 0.46 * max(lamp_v, 1)) &
                    (hb[:, :, 1] < 110)).mean()
            sc = float(dark)
            if sc > best[0]:
                best = (sc, (X0, Y0, X1 - X0, Y1 - Y0), orient)
    return best


def head_candidates(bgr, roi_top=ROI_TOP, housing_min=HOUSING_MIN):
    heads = []
    for lamp in find_lamps(bgr, roi_top):
        sc, box, orient = housing_score(bgr, lamp)
        if box is None or sc < housing_min:
            continue
        heads.append({"bbox": box, "housing": round(sc, 3),
                      "orient": orient, "lamp": lamp["colour"],
                      "lamp_r": lamp["r"], "lamp_c": lamp["c"],
                      "peak": round(float(lamp.get("peak", 0.0)), 1)})
    # one head per place, keep the best-supported
    heads.sort(key=lambda d: -(d["housing"] * d["lamp_r"] * d.get("peak", 1)))
    keep = []
    for hd in heads:
        if all(_iou(hd["bbox"], k["bbox"]) < 0.35 for k in keep):
            keep.append(hd)
        if len(keep) >= MAX_HEADS:
            break
    return keep


def _iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    i = (x2 - x1) * (y2 - y1)
    return i / float(aw * ah + bw * bh - i)


def crop_head(bgr, box, pad=0.22):
    x, y, w, h = box
    p = int(pad * max(w, h))
    x0, y0 = max(0, x - p), max(0, y - p)
    x1 = min(bgr.shape[1], x + w + p)
    y1 = min(bgr.shape[0], y + h + p)
    c = bgr[y0:y1, x0:x1]
    return c if c.size else None


class LightReader:
    """LightNet behind a small facade, with the same numpy/ONNX choice as
    the sign model."""

    def __init__(self, dirpath=None, verbose=True):
        import os
        from .infer import NumpyNet, OnnxNet, WEIGHTS, softmax
        d = dirpath or WEIGHTS
        p = os.path.join(d, "lightnet.npz")
        if not os.path.exists(p):
            raise RuntimeError("no lightnet.npz - run: python -m nv.train lights")
        base = NumpyNet(p)
        self.meta = base.meta
        self.classes = self.meta["classes"]
        self.size = base.size
        self.net = base
        self.backend = "numpy"
        onx = os.path.join(d, "lightnet.onnx")
        try:
            if os.path.exists(onx):
                self.net = OnnxNet(onx, self.meta)
                self.backend = "onnx"
        except Exception:
            pass
        self._softmax = softmax
        if verbose:
            print(f"lights: {len(self.classes)} states, {self.backend} backend")

    def read(self, crops):
        if not crops:
            return np.array([]), np.array([])
        s = self.size
        batch = np.stack([cv2.resize(c, (s, s), interpolation=cv2.INTER_AREA)
                          for c in crops])
        o = self.net(batch)
        P = self._softmax(np.asarray(o["cls"], np.float32), 1)
        i = P.argmax(1)
        return np.array([self.classes[k] for k in i]), P.max(1)


def family(state):
    if state.startswith("red"):
        return "red"
    if state.startswith("amber"):
        return "amber"
    if state.startswith("green"):
        return "green"
    return "none"


def detect(bgr, reader, roi_top=ROI_TOP, conf_min=CONF_MIN, extra=None):
    """-> list of heads with a believed state, for one frame.

    `extra` carries boxes from the learned detector. The lamp-and-housing
    search is good on a clean game render and brittle on a distant real
    signal, so the two run together and LightNet decides."""
    cands = head_candidates(bgr, roi_top)
    for b in (extra or []):
        x, y, w, h = [int(v) for v in b[:4]]
        if w < 4 or h < 4:
            continue
        if any(_iou((x, y, w, h), c["bbox"]) > 0.4 for c in cands):
            continue
        cands.append({"bbox": (x, y, w, h), "housing": 0.0,
                      "orient": "v" if h >= w else "h", "lamp": "?",
                      "lamp_r": max(2.0, min(w, h) / 3.0),
                      "lamp_c": (x + w / 2.0, y + h / 2.0), "peak": 0.0,
                      "source": "spot"})
    if not cands:
        return []
    crops, keep = [], []
    for hd in cands:
        c = crop_head(bgr, hd["bbox"])
        if c is None:
            continue
        crops.append(c); keep.append(hd)
    if not crops:
        return []
    names, confs = reader.read(crops)
    out = []
    for hd, n, cf in zip(keep, names, confs):
        if n == "not_light" or cf < conf_min:
            continue
        hd = dict(hd)
        hd.update(state=str(n), conf=float(cf), family=family(str(n)))
        out.append(hd)
    return out


class HeadTracker:
    """Associates heads across frames and only believes a state once it has
    held for HOLD readings. The cost of a wrong single frame here is an
    accusation of running a red light, so the bar is deliberately high."""

    def __init__(self, hold=HOLD, max_gap=6):
        self.tracks = []
        # Retired tracks are KEPT. They were being discarded, so a signal
        # passed in the first half of a clip vanished from the timeline
        # entirely - and with it any chance of judging what happened there.
        self.done = []
        self.hold = hold
        self.max_gap = max_gap
        self._id = 0

    @staticmethod
    def _near(a, b, slack=1.9):
        ax, ay, aw, ah = a; bx, by, bw, bh = b
        dd = ((ax + aw / 2 - bx - bw / 2) ** 2 +
              (ay + ah / 2 - by - bh / 2) ** 2) ** 0.5
        if dd > slack * max(aw, ah, bw, bh):
            return False
        r = (aw * ah) / float(bw * bh + 1e-6)
        return 0.25 < r < 4.0

    def update(self, dets, t, frame_idx, shape):
        h, w = shape[:2]
        self.shape = (h, w)
        for tr in self.tracks:
            tr["age"] += 1
        for d in dets:
            hit = None
            # Associate on IoU OR proximity. A signal head you are driving
            # at grows and climbs the frame quickly, and the geometric stage
            # may also switch which lamp slot it hypothesised, so the box can
            # jump. On IoU alone one physical light became SEVEN tracks, and
            # every fragment that ended mid-frame looked like driving past a
            # red light.
            for tr in self.tracks:
                if tr["age"] > self.max_gap:
                    continue
                if _iou(tr["bbox"], d["bbox"]) > 0.12 or \
                        self._near(tr["bbox"], d["bbox"]):
                    hit = tr
                    break
            if hit is None:
                self._id += 1
                hit = {"id": self._id, "bbox": d["bbox"], "age": 0,
                       "first_t": t, "last_t": t, "hist": [],
                       "states": [], "n": 0, "max_area": 0,
                       "believed": None, "run": 0}
                self.tracks.append(hit)
            hit.update(bbox=d["bbox"], age=0, last_t=t)
            hit["n"] += 1
            hit["max_area"] = max(hit["max_area"], d["bbox"][2] * d["bbox"][3])
            fam = d["family"]
            hit["hist"].append((t, d["state"], d["conf"], fam,
                                d["bbox"], frame_idx))
            if hit["states"] and hit["states"][-1][0] == fam:
                hit["run"] += 1
            else:
                hit["run"] = 1
            hit["states"].append((fam, t))
            if hit["run"] >= self.hold:
                hit["believed"] = fam
        keep = []
        for t_ in self.tracks:
            (keep if t_["age"] <= self.max_gap * 3 else self.done).append(t_)
        self.tracks = keep
        return self.tracks

    def all_tracks(self):
        return self.done + self.tracks

    def relevant(self, shape):
        """The head the driver is actually facing: big and central. A signal
        for the cross street is in frame too and is not the driver's."""
        h, w = shape[:2]
        best, score = None, 0.0
        for tr in self.tracks:
            if tr["age"] > 2 or tr["believed"] is None:
                continue
            x, y, bw, bh = tr["bbox"]
            cx = (x + bw / 2) / w
            a = (bw * bh) / float(w * h)
            s = a * (1.0 - min(1.0, abs(cx - 0.5) * 1.7))
            if s > score:
                best, score = tr, s
        return best


def merge_fragments(tracks, max_gap_s=2.5):
    """Join tracks that are the same physical head. One light seen for
    fifteen seconds through a windscreen is routinely picked up, dropped and
    picked up again; left unmerged, each piece reads as a separate signal."""
    out = []
    for tr in sorted(tracks, key=lambda d: d["first_t"]):
        best = None
        for p in out:
            gap = tr["first_t"] - p["last_t"]
            if gap > max_gap_s or tr["last_t"] < p["first_t"] - 0.1:
                continue
            if not (_iou(p["bbox"], tr["bbox"]) > 0.05 or
                    HeadTracker._near(p["bbox"], tr["bbox"], slack=3.0)):
                continue
            best = p
            break
        if best is None:
            out.append(dict(tr))
        else:
            best["last_t"] = max(best["last_t"], tr["last_t"])
            best["n"] += tr["n"]
            best["max_area"] = max(best["max_area"], tr["max_area"])
            best["hist"] = sorted(best["hist"] + tr["hist"], key=lambda x: x[0])
            best["states"] = sorted(best["states"] + tr["states"],
                                    key=lambda x: x[1])
            if tr["last_t"] >= best["last_t"] - 1e-6:
                best["bbox"] = tr["bbox"]
    return out


def _exit_edge(box, shape, margin=0.035):
    """Which edge of the frame the head was touching when last seen.

    Driving under a signal makes it leave through the TOP of the picture,
    or off a side. A head that simply stops being detected in the middle of
    the frame was lost by the tracker, not passed by the car - and that
    distinction is the whole difference between 'went through a red light'
    and 'a tracking dropout'."""
    h, w = shape[:2]
    x, y, bw, bh = box
    mx, my = margin * w, margin * h
    edges = []
    if y <= my:
        edges.append("top")
    if x <= mx:
        edges.append("left")
    if x + bw >= w - mx:
        edges.append("right")
    if y + bh >= h - my:
        edges.append("bottom")
    return edges


def timeline(tracks, shape, merge=True):
    """Flatten tracks into a believed-state timeline plus per-head spans."""
    h, w = shape[:2]
    if merge:
        tracks = merge_fragments(tracks)
    heads = []
    for tr in tracks:
        if tr["n"] < 2:
            continue
        spans, cur = [], None
        for fam, t in tr["states"]:
            if cur and cur["state"] == fam:
                cur["t_end"] = t
                cur["n"] += 1
            else:
                if cur and cur["n"] >= 2:
                    spans.append(cur)
                cur = {"state": fam, "t_start": t, "t_end": t, "n": 1}
        if cur and cur["n"] >= 2:
            spans.append(cur)
        x, y, bw, bh = tr["bbox"]
        heads.append({
            "id": tr["id"], "t_start": round(tr["first_t"], 2),
            "t_end": round(tr["last_t"], 2), "frames": tr["n"],
            "max_area_frac": round(tr["max_area"] / float(w * h), 5),
            "last_bbox": [int(v) for v in tr["bbox"]],
            "exit_edges": _exit_edge(tr["bbox"], shape),
            "spans": [{"state": s["state"], "t_start": round(s["t_start"], 2),
                       "t_end": round(s["t_end"], 2)} for s in spans],
            "detail": [[round(t, 2), st, round(cf, 3),
                        [int(v) for v in bb], int(fi)]
                       for t, st, cf, fam, bb, fi in tr["hist"]],
        })
    return heads
