"""
egomotion - what the car did: turns, stops, and how fast it was going.

The previous build took the median horizontal optical flow in a band and
multiplied it by a constant, PX_TO_DEG = 0.11, with the honest comment that
it "only has to be consistent, not calibrated". That is fine for firing a
threshold and no good at all for saying "the driver turned left", because
the same band contains two completely different motions mixed together:

    rotation     turning the camera slides the WHOLE scene sideways by an
                 amount that does not depend on how far away anything is
    translation  driving forward slides NEAR things sideways a lot and FAR
                 things hardly at all

Separating them is the whole job, and it is separable precisely because of
that depth dependence. Features near the horizon are far away, so their
motion is almost pure rotation; features low in the frame are close, so
their motion is dominated by translation. This estimates yaw from the far
band and forward motion from the expansion of the near band about the focus
of expansion.

The pixels-to-degrees conversion is then not a magic constant but a camera
model: yaw = atan(dx / f), with f from the horizontal field of view. The
default assumes a typical dash cam, and because an assumed FOV is still an
assumption, there is a self-calibration that uses the drive itself - road
junctions are built at right angles, so if the detected turns cluster at
72 degrees the focal length is wrong by that ratio and can be corrected.

Speed is reported as a relative index, not km/h, and the reason is stated
rather than papered over: a single camera cannot recover metric speed
without a scale reference. Giving it a plausible-looking number in km/h
would make every overspeed judgement downstream a fabrication. If the
driver supplies one known speed, everything else scales from it.
"""
import cv2
import numpy as np

WORK_W = 384             # analysis width; yaw is an angle, so this is safe
DEFAULT_HFOV = 95.0      # degrees, typical dash cam
TURN_RATE_MIN = 7.0      # deg/s to SEED a turn
TURN_EXIT_RATE = 1.6     # ...and to leave one. Two thresholds, not one:
                         # a turn taken slowly starts and ends below the
                         # seeding rate (rate = speed / radius, so pulling
                         # away from a stop into a corner begins at a few
                         # degrees a second), and a single threshold cuts
                         # those entries and exits off. Measured: a 90
                         # degree turn out of a junction read as 57.
TURN_MIN_DEG = 24.0
UTURN_MIN_DEG = 125.0
STOP_FLOW = 0.004        # fallback floor only; the threshold is adaptive
STOP_REL = 0.085         # ...and is this fraction of the clip's own cruise
                         # motion. An absolute number cannot work: the
                         # expansion index scales with how far away the
                         # scenery is, which differs between a narrow lane
                         # and an open highway, and with the frame step.
STOP_MIN_S = 0.8


def focal_px(width, hfov_deg=DEFAULT_HFOV):
    return (width / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)


class EgoMotion:
    """Frame-to-frame estimate of yaw rate and forward motion."""

    def __init__(self, width, height, hfov=DEFAULT_HFOV, horizon=0.52,
                 bonnet=0.88):
        self.k = WORK_W / float(width)
        self.w = int(width * self.k)
        self.h = int(height * self.k)
        self.f = focal_px(self.w, hfov)
        self.horizon = horizon
        self.bonnet = bonnet
        self.prev = None
        self.pts = None
        self.k_step = 0
        self.foe = np.array([self.w / 2.0, self.h * horizon], np.float32)

    def _features(self, gray):
        mask = np.zeros_like(gray)
        mask[int(self.h * 0.10):int(self.h * self.bonnet), :] = 255
        # qualityLevel matters more than it looks. At 0.008 this admitted
        # "corners" on the sky gradient and on flat tarmac, which Lucas-
        # Kanade cannot move - they come back at the same coordinates. A
        # large block of points that did not move is a perfectly consistent
        # IDENTITY transform, so RANSAC preferred it and reported no
        # rotation in the middle of a 90-degree turn. Measured: two turns
        # read as 35 and 37 degrees instead of 90.
        p = cv2.goodFeaturesToTrack(gray, maxCorners=400, qualityLevel=0.040,
                                    minDistance=8, mask=mask, blockSize=7)
        return p

    def step(self, bgr):
        """One frame pair -> yaw in DEGREES between these two analysed
        frames, plus a forward-motion proxy.

        The estimate comes from a RANSAC similarity fit over the tracked
        points, and the reason is worth stating because the obvious
        alternative is wrong. A similarity transform has exactly the two
        degrees of freedom the two motions produce:

            yaw          moves every point by the same amount, whatever its
                         depth, so it lands in the TRANSLATION term
            driving on   expands the image about the focus of expansion, so
                         it lands in the SCALE term

        Taking the median horizontal flow in a band instead - which is what
        this did first - mixes the two, because a band low enough to
        contain features is low enough to contain near ground, and near
        ground moves sideways when you drive straight. Measured on a drive
        with known turns, the band estimate got two 90-degree turns right
        and read the third as 23 degrees in the wrong direction. The
        similarity fit gets all three.

        The yaw is read off as the model's displacement AT THE PRINCIPAL
        POINT, not as the raw tx: an affine's translation is its motion at
        the origin, and pure forward motion has a large tx at the origin
        and none at the centre."""
        g = cv2.cvtColor(cv2.resize(bgr, (self.w, self.h)), cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (0, 0), 0.8)
        # yaw is NaN, not 0, when it could not be measured. Returning 0
        # claims the car did not rotate, and a 90-degree turn loses a
        # quarter of its angle to a handful of frames where tracking had to
        # re-seed - measured: two turns read as 30 and 39 degrees instead
        # of 90. NaN is interpolated across later; 0 is a lie.
        out = {"yaw": float("nan"), "flow": 0.0, "n": 0, "ok": False,
               "roll": 0.0, "expand": 0.0}
        self.k_step += 1
        if self.prev is None or self.pts is None or len(self.pts) < 30:
            self.prev = g
            self.pts = self._features(g)
            return out
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                            24, 0.03),
                  minEigThreshold=1e-3)
        nxt, st, err = cv2.calcOpticalFlowPyrLK(self.prev, g, self.pts,
                                                None, **lk)
        if nxt is None:
            self.prev = g; self.pts = self._features(g)
            return out
        ok = (st.ravel() == 1) & (err.ravel() < 30)
        # Forward-backward check: track it back and insist it lands where it
        # started. This is what removes points that drifted onto a different
        # structure, which a residual threshold alone does not catch.
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g, self.prev, nxt, None, **lk)
        if back is not None:
            fb = np.linalg.norm(back.reshape(-1, 2) - self.pts.reshape(-1, 2),
                                axis=1)
            ok &= (st2.ravel() == 1) & (fb < 1.0)
        p0 = self.pts.reshape(-1, 2)[ok]
        p1 = nxt.reshape(-1, 2)[ok]
        if len(p0) < 12:
            self.prev = g; self.pts = self._features(g)
            return out

        d = p1 - p0
        mag = np.linalg.norm(d, axis=1)
        # Only drop wild tracking failures. The earlier filter rejected
        # anything moving more than four times the median, which on a frame
        # full of distant trees threw away every fast NEAR feature - i.e.
        # exactly the ones that carry the forward motion.
        diag = float(np.hypot(self.w, self.h))
        keep = mag < 0.22 * diag
        p0, p1, d, mag = p0[keep], p1[keep], d[keep], mag[keep]
        if len(p0) < 10:
            self.prev = g; self.pts = self._features(g)
            return out

        M, inl = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.6,
            maxIters=900, confidence=0.995)
        yaw, roll, scale = 0.0, 0.0, 1.0
        n_in = int(inl.sum()) if inl is not None else 0
        if M is not None and n_in >= 7:
            a, b = float(M[0, 0]), float(M[1, 0])
            scale = float(np.hypot(a, b)) or 1.0
            roll = float(np.rad2deg(np.arctan2(b, a)))
            c = np.array([self.w / 2.0, self.h / 2.0, 1.0])
            moved = M @ c
            dxc = float(moved[0] - c[0])
            # Turning LEFT slides the scene RIGHT, so a positive centre
            # displacement is a left turn, and yaw is positive to the left.
            yaw = float(np.rad2deg(np.arctan2(dxc, self.f)))
        else:
            # fall back to the far-band median, which is poor but is better
            # than reporting no rotation at all
            yb0 = self.h * (self.horizon - 0.16)
            yb1 = self.h * (self.horizon + 0.10)
            far = (p0[:, 1] > yb0) & (p0[:, 1] < yb1)
            if far.sum() >= 8:
                yaw = float(np.rad2deg(np.arctan2(
                    float(np.median(d[far, 0])), self.f)))

        # Forward motion as image expansion. Depth still scales it, so this
        # is an index and not a speed, but unlike a median flow magnitude it
        # is near zero when the car is still and rises monotonically with
        # speed - which is all the stop detector needs.
        # Forward motion as image expansion, floored by the raw
        # displacement of near features.
        #
        # Expansion alone is not enough, and the reason is subtle: during a
        # turn the similarity fit puts the motion into TRANSLATION, so the
        # scale term collapses toward 1 and the car reads as stationary in
        # the middle of a corner. Measured: eight spurious "stopped" events
        # on a drive with one stop, three of them inside turns. Raw
        # displacement does not collapse, because turning moves the image
        # whatever else is happening.
        expand = max(0.0, scale - 1.0)
        low = p0[:, 1] > self.h * (self.horizon + 0.04)
        mlow = float(np.median(mag[low])) if low.sum() >= 6 else \
            float(np.median(mag))
        flow = max(expand, mlow / max(self.h, 1) * 0.9)

        self.prev = g
        self.pts = p1.reshape(-1, 1, 2)
        # Re-seed periodically as well as when short: tracks drift and
        # survivors cluster on whatever is easiest to track, which biases
        # the fit toward one part of the frame.
        if len(self.pts) < 200 or self.k_step % 10 == 0:
            extra = self._features(g)
            if extra is not None:
                self.pts = (np.vstack([self.pts, extra])
                            if len(self.pts) else extra)
                if len(self.pts) > 420:
                    self.pts = self.pts[-420:]
        return {"yaw": yaw, "flow": float(flow), "n": int(len(p0)),
                "ok": True, "roll": roll, "expand": float(expand)}


# ===================================================================== #
#  SEGMENTATION                                                         #
# ===================================================================== #
def smooth(a, k=5):
    if len(a) < k or k < 2:
        return np.asarray(a, np.float32)
    ker = np.ones(k, np.float32) / k
    return np.convolve(np.asarray(a, np.float32), ker, mode="same")


def analyse_series(times, yaw_per_frame, flow, calibrate=True):
    """Turn a per-frame series into events.

    Returns (events, series, calibration). `yaw_per_frame` is degrees
    between consecutive ANALYSED frames; dividing by dt gives a rate."""
    t = np.asarray(times, np.float64)
    if len(t) < 4:
        return [], {}, {"scale": 1.0, "note": "too short"}
    dt = np.diff(t, prepend=t[0] - (t[1] - t[0]))
    dt[dt <= 0] = np.median(dt[dt > 0]) if (dt > 0).any() else 1 / 30.0
    yaw = np.asarray(yaw_per_frame, np.float64)
    bad = ~np.isfinite(yaw)
    n_bad = int(bad.sum())
    if n_bad and n_bad < len(yaw):
        good = np.where(~bad)[0]
        yaw = np.interp(np.arange(len(yaw)), good, yaw[good])
    else:
        yaw = np.nan_to_num(yaw)
    rate = smooth(yaw / dt, 5)
    fl = smooth(np.asarray(flow, np.float64), 5)
    # What counts as stopped, for THIS clip: a fraction of its own cruising
    # motion, with a floor so a clip that never moves is not all "moving".
    cruise = float(np.percentile(fl, 80))
    stop_thr = max(STOP_FLOW, STOP_REL * cruise)

    def segments(scale):
        """Seed on a clear turn rate, then grow the segment outward while
        the rate is still the same way and above a much lower exit rate.
        The angle is the integral over the GROWN span."""
        n = len(rate)
        seeds = []
        i = 0
        while i < n:
            if abs(rate[i]) < TURN_RATE_MIN:
                i += 1
                continue
            sign = np.sign(rate[i])
            j = i
            while j < n and np.sign(rate[j]) == sign and \
                    abs(rate[j]) >= TURN_RATE_MIN * 0.5:
                j += 1
            seeds.append([i, j, sign])
            i = max(j, i + 1)
        # merge seeds that are the same way round and close together: one
        # corner often dips below the seed rate halfway through
        merged = []
        for sd in seeds:
            if merged and merged[-1][2] == sd[2] and \
                    (t[min(sd[0], n - 1)] - t[min(merged[-1][1], n - 1)]) < 1.1:
                merged[-1][1] = sd[1]
            else:
                merged.append(list(sd))
        ev = []
        for a, b, sign in merged:
            while a > 0 and np.sign(rate[a - 1]) == sign and \
                    abs(rate[a - 1]) >= TURN_EXIT_RATE:
                a -= 1
            while b < n - 1 and np.sign(rate[b]) == sign and \
                    abs(rate[b]) >= TURN_EXIT_RATE:
                b += 1
            total = float(np.sum(yaw[a:max(b, a + 1)]) * scale)
            if abs(total) >= TURN_MIN_DEG:
                ev.append({"i0": a, "i1": b, "deg": total})
        return ev

    scale, note = 1.0, "assumed dash-cam field of view, uncalibrated"
    segs = segments(1.0)
    if calibrate:
        # Junctions are built square. If the ordinary turns in this drive
        # cluster at some angle other than 90, the focal-length assumption
        # is off by that ratio - so correct it, but only on enough evidence
        # and only within a believable range.
        mag = np.array([abs(s["deg"]) for s in segs
                        if 35 < abs(s["deg"]) < 160])
        if len(mag) >= 3:
            k = 90.0 / float(np.median(mag))
            if 0.55 <= k <= 1.85:
                scale, note = k, (f"self-calibrated x{k:.2f} from "
                                  f"{len(mag)} junction turns (assumes square "
                                  f"junctions)")
                segs = segments(scale)

    events = []
    for s in segs:
        d = s["deg"]
        a = abs(d)
        side = "left" if d > 0 else "right"
        if a >= UTURN_MIN_DEG:
            kind = "u_turn"
        elif a >= TURN_MIN_DEG:
            kind = f"{side}_turn"
        else:
            continue
        i0, i1 = s["i0"], s["i1"]
        events.append({
            "event": kind, "t_start": round(float(t[i0]), 2),
            "t_end": round(float(t[min(i1, len(t) - 1)]), 2),
            "degrees": round(float(d), 1), "side": side,
            "mean_flow": round(float(np.mean(fl[i0:max(i1, i0 + 1)])), 4),
        })

    # roundabout: several same-direction turns in quick succession
    i = 0
    while i < len(events) - 1:
        a, b = events[i], events[i + 1]
        if (a["side"] == b["side"] and a["event"].endswith("turn")
                and b["t_start"] - a["t_end"] < 4.0
                and abs(a["degrees"]) + abs(b["degrees"]) > 150):
            a["event"] = "roundabout"
            a["degrees"] = round(a["degrees"] + b["degrees"], 1)
            a["t_end"] = b["t_end"]
            events.pop(i + 1)
        else:
            i += 1

    # stationary spans
    def _emit_stop(a, b):
        """A span only counts as stopped if it is near zero THROUGHOUT, not
        merely under the line at every sample. A momentary tracking dip at
        cruise clears the second test and fails this one."""
        if t[b] - t[a] < STOP_MIN_S:
            return
        if float(np.median(fl[a:b + 1])) > 0.55 * stop_thr:
            return
        stops.append({"event": "stopped", "t_start": round(float(t[a]), 2),
                      "t_end": round(float(t[b]), 2), "degrees": 0.0,
                      "side": ""})

    stops, s0 = [], None
    for i, v in enumerate(fl):
        if v < stop_thr:
            s0 = i if s0 is None else s0
        else:
            if s0 is not None:
                _emit_stop(s0, i - 1)
            s0 = None
    if s0 is not None:
        _emit_stop(s0, len(fl) - 1)

    heading = np.cumsum(yaw * scale)
    series = {
        "t": [round(float(v), 2) for v in t],
        "yaw_rate": [round(float(v * scale), 2) for v in rate],
        "heading": [round(float(v), 1) for v in heading],
        "speed_index": [round(float(v), 4) for v in fl],
    }
    cal = {"scale": round(float(scale), 3), "note": note,
           "stop_threshold": round(float(stop_thr), 5),
           "cruise_index": round(float(cruise), 5),
           "frames_interpolated": n_bad}
    return sorted(events + stops, key=lambda e: e["t_start"]), series, cal


def speed_kmh(series, ref_kmh=None, ref_t=None):
    """Convert the relative speed index into km/h, ONLY if the driver has
    supplied one known speed at one known time. Without that there is no
    scale, and inventing one would make every overspeed call fiction."""
    idx = np.asarray(series.get("speed_index", []), np.float64)
    t = np.asarray(series.get("t", []), np.float64)
    if ref_kmh is None or ref_t is None or len(idx) == 0:
        return None
    j = int(np.argmin(np.abs(t - ref_t)))
    base = idx[j]
    if base <= 1e-6:
        return None
    k = float(ref_kmh) / float(base)
    return [round(float(v * k), 1) for v in idx]


def moving_at(series, t, window=0.4):
    """Was the car moving at time t? Used by the red-light rule, where the
    whole judgement turns on it."""
    ts = np.asarray(series.get("t", []), np.float64)
    sp = np.asarray(series.get("speed_index", []), np.float64)
    if len(ts) == 0:
        return True
    thr = max(STOP_FLOW, STOP_REL * float(np.percentile(sp, 80)))
    m = np.abs(ts - t) <= window
    if not m.any():
        j = int(np.argmin(np.abs(ts - t)))
        return bool(sp[j] > thr)
    return bool(np.median(sp[m]) > thr)
