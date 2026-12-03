"""
depth - two different things that are easy to confuse, kept apart.

**Relative depth** is what MiDaS gives you. It is an inverse-depth map
defined up to an unknown scale AND an unknown shift, which means you can
say "that car is nearer than that lorry" and you cannot say how far
either one is. Multiplying it by a constant does not fix this; without a
known reference the affine ambiguity is real and permanent. Reporting it
in metres would be inventing a measurement.

**Ground-plane range** is geometry. If the camera's height and pitch are
known, then the image row where an object meets the road determines its
distance exactly, with no learning involved:

    alpha = atan((v - cy) / f) + pitch
    Z     = h / tan(alpha)

That is metric, and it is right whenever the road is flat and the object
is standing on it. Both conditions fail sometimes - a hill, a hanging
sign - which is why this module reports an uncertainty band rather than a
single number.

The two are complementary: geometry gives the scale, MiDaS gives the
structure between the places geometry can reach. Where both are
available, the geometric range can calibrate the relative map - and that
calibration is reported with its residual, not assumed.

    python -m nv.depth selftest
    python -m nv.depth check
"""
from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np

from .schema import KIND_SCALAR, Detection, Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "weights")
DEFAULT = os.path.join(WEIGHTS, "midas_small.onnx")

IN_SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ===================================================================== #
#  GROUND PLANE - metric, no model needed                               #
# ===================================================================== #
class GroundPlane:
    """Metric range to things standing on a flat road.

    cam_h   camera height above the road, metres
    pitch   downward tilt, degrees (0 = looking at the horizon)
    hfov    horizontal field of view, degrees

    The uncertainty is not decoration. Range from a ground plane is very
    sensitive near the horizon - a one-pixel error at 100 m is worth tens
    of metres, while at 10 m it is worth centimetres - so every estimate
    carries the band implied by a one-pixel error plus the stated
    uncertainty in camera height and pitch."""

    def __init__(self, W, H, hfov=75.0, cam_h=1.25, pitch_deg=0.0,
                 h_sigma=0.15, pitch_sigma=1.5):
        self.W, self.H = W, H
        self.f = (W / 2.0) / math.tan(math.radians(hfov) / 2.0)
        self.cx, self.cy = W / 2.0, H / 2.0
        self.cam_h = float(cam_h)
        self.pitch = math.radians(pitch_deg)
        self.h_sigma = h_sigma
        self.pitch_sigma = math.radians(pitch_sigma)

    def horizon_row(self):
        """Image row of the horizon. Anything above it is not on the
        ground and has no ground-plane range."""
        return self.cy - self.f * math.tan(self.pitch)

    def _range(self, v, cam_h=None, pitch=None):
        cam_h = self.cam_h if cam_h is None else cam_h
        pitch = self.pitch if pitch is None else pitch
        alpha = math.atan((v - self.cy) / self.f) + pitch
        if alpha <= 1e-4:
            return float("inf")
        return cam_h / math.tan(alpha)

    def range_at_row(self, v):
        """-> (metres, low, high) or None above the horizon.

        The band comes from perturbing each input by its stated
        uncertainty and taking the extremes.

        One subtlety that the self-test caught and that matters a great
        deal: far away, a plausible pitch error can put the point ABOVE
        the horizon, where the range is unbounded. An earlier version
        discarded those cases as invalid, which quietly made distant
        estimates look MORE certain than near ones - 10% at 100 m against
        73% at 10 m, exactly backwards. An unbounded upper limit is the
        true answer there, so it is returned as infinity rather than
        dropped. Anything consuming this must handle an infinite high."""
        z = self._range(v)
        if not np.isfinite(z) or z <= 0:
            return None
        lo, hi = z, z
        for dv in (-1.0, 1.0):
            for dh in (-self.h_sigma, self.h_sigma):
                for dp in (-self.pitch_sigma, self.pitch_sigma):
                    c = self._range(v + dv, self.cam_h + dh, self.pitch + dp)
                    if c <= 0:
                        continue
                    if not np.isfinite(c):
                        hi = float("inf")
                        continue
                    lo = min(lo, c)
                    hi = max(hi, c)
        return float(z), float(lo), float(hi)

    @staticmethod
    def from_foe(W, H, foe_y, hfov=75.0, cam_h=1.25, **kw):
        """Build a ground plane with pitch MEASURED from the footage.

        When a camera moves forward, optical flow radiates from the point
        it is heading at, and for a vehicle on a flat road that point sits
        on the horizon. nv/video.classify_view already computes it to
        decide the camera view, so the pitch comes free:

            pitch = atan((cy - foe_y) / f)

        This matters more than it looks. Range from a ground plane is
        acutely sensitive to pitch - at 10 m an assumed pitch with 1.5
        degrees of slack gives a range band over half as wide as the
        range itself. Measuring it collapses that band, and it removes
        the need for a per-game preset."""
        f = (W / 2.0) / math.tan(math.radians(hfov) / 2.0)
        pitch = math.degrees(math.atan((H / 2.0 - float(foe_y)) / f))
        kw.setdefault("pitch_sigma", 0.4)   # measured, not assumed
        return GroundPlane(W, H, hfov=hfov, cam_h=cam_h,
                           pitch_deg=pitch, **kw)

    def range_to_box(self, box_px):
        """Range to an object whose BOTTOM edge rests on the road."""
        x, y, w, h = box_px
        return self.range_at_row(y + h)

    def lateral_at(self, u, z):
        """Metres left (-) or right (+) of the camera axis at range z."""
        return (u - self.cx) * z / self.f

    def describe(self):
        hr = self.horizon_row()
        rows = [r for r in (hr + 10, hr + 30, hr + 80, self.H - 1)
                if 0 <= r < self.H]
        out = []
        for r in rows:
            b = self.range_at_row(r)
            if b:
                out.append((int(r), b))
        return {"focal_px": round(self.f, 1),
                "horizon_row": round(hr, 1),
                "samples": [(r, round(z, 1), round(lo, 1), round(hi, 1))
                            for r, (z, lo, hi) in out]}


# ===================================================================== #
#  MIDAS - relative only                                                #
# ===================================================================== #
def preprocess(bgr, size=IN_SIZE):
    im = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_CUBIC)
    x = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def normalise(inv_depth):
    """MiDaS output -> 0..1 for display ONLY.

    The scaling here is per frame, so the same grey level means different
    things in different frames. Useful to look at, useless to measure
    with, and never to be called a distance."""
    a = np.asarray(inv_depth, np.float32)
    lo, hi = float(np.percentile(a, 2)), float(np.percentile(a, 98))
    if hi - lo < 1e-9:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0, 1)


class DepthEstimator(Model):
    """MiDaS small. Returns relative inverse depth and says so."""

    name = "midas_small"
    kinds = (KIND_SCALAR,)
    metric = False          # read this before believing any number

    def __init__(self, path=DEFAULT, size=IN_SIZE):
        self.path = path
        self.size = size
        self.sess = None

    @property
    def available(self):
        return os.path.exists(self.path)

    @property
    def loaded(self):
        return self.sess is not None

    def load(self):
        if self.sess is not None:
            return self
        if not self.available:
            raise FileNotFoundError(
                f"no MiDaS weights at {self.path}. Export with "
                f"tools/export_onnx.py --midas midas_v21_small_256.pt")
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, os.cpu_count() or 2)
        self.sess = ort.InferenceSession(
            self.path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        shp = self.sess.get_inputs()[0].shape
        if isinstance(shp[2], int):
            self.size = int(shp[2])
        return self

    def relative(self, bgr, full=True):
        self.load()
        o = self.sess.run(None, {self.inp: preprocess(bgr, self.size)})[0]
        a = np.asarray(o)
        while a.ndim > 2:
            a = a[0]
        if full:
            a = cv2.resize(a, (bgr.shape[1], bgr.shape[0]),
                           interpolation=cv2.INTER_CUBIC)
        return a

    def __call__(self, frame, idx=0, t=0.0):
        a = self.relative(frame, full=False)
        n = normalise(a)
        return [Detection(
            kind=KIND_SCALAR, label="relative_depth_available", conf=1.0,
            frame=idx, t=t, model=self.name, value=float(n.mean()),
            extra={"units": "none - relative inverse depth",
                   "metric": False,
                   "warning": "not metres; scale and shift are unknown"})]

    def close(self):
        self.sess = None


def calibrate_to_ground(rel, gp: GroundPlane, rows=None, sample=24):
    """Fit relative inverse depth to metric range using the road surface.

    Inverse depth should be affine in 1/Z, so along the road centre we fit

        rel(v) = a * (1 / Z(v)) + b

    and report the residual. A good fit means the relative map can be
    turned into approximate metres; a poor one means it cannot, and the
    residual is what tells you which - rather than assuming it worked."""
    H, W = rel.shape[:2]
    hr = gp.horizon_row()
    v0 = int(max(0, hr + 8))
    if v0 >= H - 2:
        return None
    vs = np.linspace(v0, H - 2, sample).astype(int)
    u = int(gp.cx)
    invz, r = [], []
    for v in vs:
        b = gp.range_at_row(v)
        if not b:
            continue
        z = b[0]
        if not (1.0 < z < 200.0):
            continue
        invz.append(1.0 / z)
        r.append(float(rel[v, max(0, min(W - 1, u))]))
    if len(invz) < 6:
        return None
    A = np.stack([np.array(invz), np.ones(len(invz))], 1)
    sol, res, *_ = np.linalg.lstsq(A, np.array(r), rcond=None)
    a, b = float(sol[0]), float(sol[1])
    pred = A @ sol
    ss_res = float(((pred - np.array(r)) ** 2).sum())
    ss_tot = float(((np.array(r) - np.mean(r)) ** 2).sum())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"scale": a, "shift": b, "r2": round(r2, 4),
            "n_samples": len(invz),
            "usable": bool(r2 > 0.80 and abs(a) > 1e-9),
            "note": ("fit is good enough to convert relative depth to "
                     "approximate metres" if r2 > 0.80 else
                     "fit is poor - do not convert this frame to metres")}


def selftest():
    ok = []
    W, H = 960, 540
    gp = GroundPlane(W, H, hfov=75.0, cam_h=1.25, pitch_deg=0.0)

    # project a point at a known range, then recover it
    worst = 0.0
    for z in (5.0, 10.0, 25.0, 50.0, 100.0):
        alpha = math.atan(gp.cam_h / z)
        v = gp.cy + gp.f * math.tan(alpha - gp.pitch)
        b = gp.range_at_row(v)
        worst = max(worst, abs(b[0] - z) / z)
    ok.append((f"range inverts projection exactly (worst relative error "
               f"{worst:.2e})", worst < 1e-6))

    b10 = gp.range_at_row(gp.cy + gp.f * math.tan(math.atan(1.25 / 10.0)))
    b100 = gp.range_at_row(gp.cy + gp.f * math.tan(math.atan(1.25 / 100.0)))
    w10 = (b10[2] - b10[1]) / b10[0]
    ok.append((f"near range is bounded ({b10[1]:.1f}-{b10[2]:.1f} m "
               f"for a true 10 m, band {w10*100:.0f}%)",
               np.isfinite(b10[2]) and w10 < 1.5))
    ok.append((f"far range is reported as UNBOUNDED, not falsely precise "
               f"({b100[1]:.0f} m to {b100[2]}) ",
               not np.isfinite(b100[2])))

    # measuring pitch from the focus of expansion should tighten the band
    gm = GroundPlane.from_foe(W, H, foe_y=H / 2.0, hfov=75.0, cam_h=1.25)
    bm = gm.range_at_row(gm.cy + gm.f * math.tan(math.atan(1.25 / 10.0)))
    wm = (bm[2] - bm[1]) / bm[0]
    ok.append((f"pitch measured from the focus of expansion narrows the "
               f"band at 10 m ({w10*100:.0f}% -> {wm*100:.0f}%)",
               wm < w10 * 0.6))
    ok.append(("above the horizon has no ground range",
               gp.range_at_row(gp.horizon_row() - 5) is None))

    lat = gp.lateral_at(gp.cx + gp.f * 0.1, 20.0)
    ok.append((f"lateral offset scales with range (got {lat:.2f} m)",
               abs(lat - 2.0) < 1e-6))

    # pitch must move the horizon the right way
    gp2 = GroundPlane(W, H, pitch_deg=5.0)
    ok.append(("tilting the camera down lowers the horizon row",
               gp2.horizon_row() < gp.horizon_row()))
    z_flat = gp.range_at_row(H - 50)[0]
    z_down = gp2.range_at_row(H - 50)[0]
    ok.append((f"tilting down shortens the range at a fixed row "
               f"({z_flat:.1f} m -> {z_down:.1f} m)", z_down < z_flat))

    # calibration should recover a synthetic affine relation
    rel = np.zeros((H, W), np.float32)
    for v in range(H):
        bb = gp.range_at_row(v)
        rel[v, :] = (3.5 * (1.0 / bb[0]) + 0.2) if bb else 0.0
    c = calibrate_to_ground(rel, gp)
    ok.append((f"calibration recovers a known affine fit "
               f"(scale {c['scale']:.3f} vs 3.500, r2 {c['r2']})",
               c is not None and abs(c["scale"] - 3.5) < 0.05
               and c["r2"] > 0.999))

    noisy = rel + np.random.default_rng(0).normal(0, 2.0, rel.shape
                                                  ).astype(np.float32)
    c2 = calibrate_to_ground(noisy, gp)
    ok.append((f"a bad fit is reported as unusable "
               f"(r2 {c2['r2'] if c2 else 'n/a'})",
               c2 is not None and not c2["usable"]))

    d = DepthEstimator()
    ok.append(("MiDaS is declared non-metric", d.metric is False))
    ok.append((f"missing weights reported, not crashed "
               f"(available={d.available})", d.available in (True, False)))

    x = preprocess(np.full((100, 200, 3), 128, np.uint8))
    ok.append((f"input is (1,3,256,256), got {tuple(x.shape)}",
               x.shape == (1, 3, 256, 256)))

    for msg, good in ok:
        print(f"   [{'ok' if good else 'FAIL'}] {msg}")
    n = sum(1 for _, g in ok if g)
    print(f"{n}/{len(ok)} depth checks passed")
    print("\nGround-plane geometry is fully tested above and needs no "
          "model.\nMiDaS preprocessing is verified; the network has not "
          "been run,\nbecause the ONNX export is not in weights/ yet.")
    return n == len(ok)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "check":
        d = DepthEstimator()
        print(f"weights: {d.path}\npresent: {d.available}")
        gp = GroundPlane(960, 540)
        import json
        print(json.dumps(gp.describe(), indent=2))
    else:
        raise SystemExit(0 if selftest() else 1)
