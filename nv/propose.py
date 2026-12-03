"""
propose - finds things in a frame that might be a sign.

The previous build segmented colour with fixed HSV windows after a CLAHE
pass. That works on game footage, where exposure is synthetic and stable,
and it is fragile on real footage for a specific reason: an HSV window is a
statement about absolute brightness and saturation, and a camera driving
from sun into shade changes both by more than the window is wide. Worse,
CLAHE on V amplifies whatever is in the shadows, which on a graded image
pushes foliage and dark housings into the blue mask - the measured cause of
119 of 218 false tracks on one real drive.

So the colour evidence here is a RATIO, not a window:

    redness  = (R - max(G,B)) / (R+G+B)

That is the fraction of the pixel's total energy that is specifically red.
Scale the whole image by any exposure factor and it does not change. It is
the standard opponent-colour construction used for sign detection precisely
because of that invariance, and it is why this stage survives a tunnel.

Saturation still gates it, loosely, to keep grey asphalt out.

A second, achromatic channel exists because American regulatory signs -
SPEED LIMIT, DO NOT ENTER, ONE WAY - have no colour at all. Those are found
as high-contrast quadrilaterals instead.

Nothing here tries to be the classifier. Proposals are deliberately loose
and overlapping; the network does the rejecting, and it is much better at
it than any geometric rule. The one thing this stage must not do is MISS,
because a sign never proposed cannot be recovered downstream.
"""
import cv2
import numpy as np

MIN_AREA = 110
MIN_DIM = 13
MAX_DIM = 420
MAX_AREA_FRAC = 0.22
ASPECT = (0.33, 3.1)
SOLIDITY = 0.50
BONNET_FRAC = 0.90
HUD_TOL = 6

_K = {k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
      for k in (3, 5, 9)}


def colour_evidence(bgr):
    """Opponent-colour ratio maps in [0,1], exposure-invariant by
    construction. Returns uint8 masks keyed by colour family."""
    f = bgr.astype(np.float32) + 1.0
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    tot = b + g + r
    mx = np.maximum(np.maximum(b, g), r)
    mn = np.minimum(np.minimum(b, g), r)
    sat = (mx - mn) / mx                       # relative, not HSV's absolute

    redness = (r - np.maximum(g, b)) / tot
    blueness = (b - np.maximum(r, g)) / tot
    yellowness = (r + g - 2.0 * b) / tot

    # thresholds are on a ratio, so they do not move with exposure
    red = ((redness > 0.085) & (sat > 0.22)).astype(np.uint8) * 255
    blue = ((blueness > 0.070) & (sat > 0.26)).astype(np.uint8) * 255
    yellow = ((yellowness > 0.150) & (sat > 0.28) &
              (redness > -0.02)).astype(np.uint8) * 255
    return {"red": red, "blue": blue, "yellow": yellow}, sat


def achromatic_evidence(gray, sat):
    """High-contrast, low-saturation plates: US regulatory signs, and the
    white border of a European one when the red has faded out."""
    g = cv2.GaussianBlur(gray, (0, 0), 1.1)
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, -9)
    th[sat > 0.42] = 0
    return th


def _boxes_from(mask, h, w, ks, hud, bonnet, source):
    out = []
    for k in ks:
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K[k], iterations=2)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.contourArea(c)
            if a < MIN_AREA or a > MAX_AREA_FRAC * h * w:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if min(bw, bh) < MIN_DIM or max(bw, bh) > MAX_DIM:
                continue
            if not ASPECT[0] < bw / float(bh) < ASPECT[1]:
                continue
            if y + bh > bonnet * h:
                continue
            if hud is not None and _in_hud(hud, (x, y, bw, bh)):
                continue
            hull = cv2.contourArea(cv2.convexHull(c))
            if hull <= 0 or a / hull < SOLIDITY:
                continue
            out.append({"bbox": (x, y, bw, bh), "cnt": c, "area": a,
                        "colour": source})
    return out


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(aw * ah + bw * bh - inter)


def nms(items, thr=0.45, key=None, boxes=None):
    order = sorted(range(len(items)),
                   key=(lambda i: key(items[i])) if key else (lambda i: i))
    keep = []
    for i in order:
        b = boxes[i] if boxes else items[i]["bbox"]
        if all(iou(b, boxes[j] if boxes else items[j]["bbox"]) < thr
               for j in keep):
            keep.append(i)
    return [items[i] for i in keep] if boxes is None else keep


def _in_hud(hud, box):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    for hx, hy, hw, hh in hud:
        if (hx - HUD_TOL <= cx <= hx + hw + HUD_TOL and
                hy - HUD_TOL <= cy <= hy + hh + HUD_TOL):
            return True
    return False


def structure(gray, box, cnt):
    """Contrast inside the candidate. A flat blob carries no symbol, and
    rejecting it here is far cheaper than a forward pass."""
    x, y, w, h = box
    crop = gray[y:y + h, x:x + w]
    if crop.size == 0:
        return 0.0
    m = np.zeros(crop.shape[:2], np.uint8)
    if cnt is not None:
        cv2.drawContours(m, [cnt - np.array([[x, y]])], -1, 255, -1)
    else:
        m[:] = 255
    v = crop[m > 0]
    return float(v.std()) if v.size > 20 else 0.0


def from_boxes(boxes, source="spot"):
    """Turn plain (x,y,w,h) boxes into proposals, so a learned detector's
    output can join the colour stage's on equal terms."""
    out = []
    for b in boxes:
        x, y, w, h = [int(v) for v in b[:4]]
        if w < 4 or h < 4:
            continue
        cnt = np.array([[[x, y]], [[x + w, y]], [[x + w, y + h]],
                        [[x, y + h]]], np.int32)
        out.append({"bbox": (x, y, w, h), "cnt": cnt, "area": float(w * h),
                    "colour": source})
    return out


def candidates(bgr, hud=None, bonnet=BONNET_FRAC, min_struct=16.0,
               achromatic=True, scale_boost=1.0, extra=None):
    """-> list of proposals, overlaps resolved only very loosely.

    `extra` is where the learned detector's boxes come in. They are NOT a
    replacement for the colour stage and the two are kept side by side on
    purpose: measured on real Indian photographs the colour stage finds 39%
    of signs and cannot exceed about 0.75 at any threshold, while on
    game-engine footage - clean, saturated, high contrast - it is excellent
    and essentially free. The union costs one extra forward pass a frame
    and is never worse than either alone.

    Boxes passed in `extra` skip the geometric and contrast filters. Those
    filters exist to thin out colour blobs; a detector's box has already
    been judged by a network that is better at it."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    masks, sat = colour_evidence(bgr)
    out = []
    for name, m in masks.items():
        out += _boxes_from(m, h, w, (3, 9), hud, bonnet, name)
    if achromatic:
        th = achromatic_evidence(gray, sat)
        out += _boxes_from(th, h, w, (5,), hud, bonnet, "mono")
    keep = []
    for c in out:
        if structure(gray, c["bbox"], c["cnt"]) < min_struct:
            continue
        keep.append(c)
    if extra:
        keep = list(extra) + keep
    # 0.82, not 0.45: a speed roundel inscribed in its backing plate overlaps
    # the plate at about 0.6, and the number is on the roundel. Overlaps are
    # settled after classification, by confidence, which is the only stage
    # that knows which box framed the sign better.
    return nms(keep, thr=0.82, key=lambda d: -d["area"])


def crop_of(bgr, c, pad_frac=0.12):
    """The single place a proposal becomes a (crop, mask) pair, so a
    training crop and a live crop are framed the same way."""
    x, y, w, h = c["bbox"]
    pad = int(pad_frac * max(w, h))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1 = min(bgr.shape[1], x + w + pad)
    y1 = min(bgr.shape[0], y + h + pad)
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None, None
    m = np.zeros(crop.shape[:2], np.uint8)
    if c.get("cnt") is not None:
        cv2.drawContours(m, [c["cnt"] - np.array([[x0, y0]])], -1, 255, -1)
    else:
        m[:] = 255
    if pad >= 3:
        m = cv2.dilate(m, np.ones((pad, pad), np.uint8))
    return crop, m


def interior_of(bgr, c, shrink=0.34):
    """The inside of a round plate, re-framed to fill the crop - what the
    digit reader needs. Returns None when there is no usable interior."""
    x, y, w, h = c["bbox"]
    a = int(min(w, h) * shrink)
    x0, y0 = x + a, y + a
    x1, y1 = x + w - a, y + h - a
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    crop = bgr[max(0, y0):y1, max(0, x0):x1]
    return crop if crop.size else None


def learn_static(cap_path, samples=22, bonnet=BONNET_FRAC):
    """Boxes that appear at the same place for the whole clip are furniture:
    a minimap, a timestamp burn-in, a bonnet reflection, a dashboard. A real
    sign enters, grows and leaves, so it never does this.

    This replaces blanking a fixed fraction of the frame, which also threw
    away every sign you drive close to."""
    cap = cv2.VideoCapture(cap_path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 4:
        cap.release()
        return []
    idx = np.linspace(0, max(0, total - 1), samples).astype(int)
    seen = []
    for t, fi in enumerate(idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frame = cap.read()
        if not ok:
            continue
        for c in candidates(frame, hud=None, bonnet=bonnet):
            seen.append((t, c["bbox"]))
    cap.release()
    clusters = []
    for t, b in seen:
        for cl in clusters:
            if iou(cl["box"], b) > 0.55:
                cl["t"].add(t); cl["n"] += 1
                break
        else:
            clusters.append({"box": b, "t": {t}, "n": 1})
    need = max(3, int(0.45 * len(idx)))
    return [cl["box"] for cl in clusters
            if len(cl["t"]) >= need and (max(cl["t"]) - min(cl["t"])) >= need]
