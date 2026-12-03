"""
video - take in almost any clip and say honestly what it is.

The audit found three input bugs, all real and all silent:

  * Container rotation was never read, so portrait phone footage was fed
    to every model on its side. Signs lay horizontal, the horizon stood
    vertical, and the ego-motion estimator measured yaw along the wrong
    axis.
  * Timestamps came from `n / CAP_PROP_FPS`. Screen-recorded gameplay -
    OBS, ShadowPlay, exactly what this project targets - is routinely
    variable frame rate, so event times drifted. Since the rule engine
    correlates events in SECONDS, drift corrupted the judgements, not
    just the display.
  * One hard-coded horizontal field of view for all input, used to turn
    pixel displacement into degrees of yaw.

The fourth problem is not a bug but an assumption: every model here
expects a forward-facing road camera. Hand it third-person chase footage
and it will answer confidently about a lane that is not where it thinks.
So this module also classifies the view and says which models are
meaningful for it, rather than letting the rest of the system assume.

    python -m nv.video probe FILE
    python -m nv.video view FILE
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

# How the view was judged, and what it means for the rest of the system.
VIEW_FORWARD = "forward"        # dash/bonnet camera looking down the road
VIEW_CHASE = "chase"            # third person, own vehicle in frame
VIEW_EXTERNAL = "external"      # cinematic, replay, orbiting, not ego-aligned
VIEW_STATIC = "static"          # camera is not moving
VIEW_UNKNOWN = "unknown"

# Which models mean anything for which view. The lane geometry and
# ego-motion models are only valid from a forward camera; signs and lights
# can be read from any view that happens to contain them.
VIEW_OK = {
    VIEW_FORWARD: ("signs", "lights", "lane", "egomotion", "objects"),
    VIEW_CHASE: ("signs", "lights", "objects"),
    VIEW_EXTERNAL: ("signs", "lights", "objects"),
    VIEW_STATIC: ("signs", "lights", "objects"),
    VIEW_UNKNOWN: ("signs", "lights", "objects"),
}

# A field of view to assume when the file does not say, per source. Only
# used when the caller gives none; it is a documented guess, not a
# measurement, and probe() reports it as such.
FOV_GUESS = {"gta": 50.0, "beamng": 75.0, "assetto": 56.0,
             "dashcam": 110.0, "gopro": 120.0, "phone": 68.0}
DEFAULT_FOV = 75.0


@dataclass
class VideoInfo:
    path: str
    ok: bool
    width: int = 0
    height: int = 0
    rotation: int = 0            # degrees clockwise to APPLY
    out_width: int = 0           # after rotation
    out_height: int = 0
    n_frames: int = 0
    fps_nominal: float = 0.0
    fps_measured: float = 0.0
    duration: float = 0.0
    codec: str = ""
    vfr: bool = False
    vfr_spread: float = 0.0      # sd/mean of frame intervals
    aspect: float = 0.0
    portrait: bool = False
    has_timestamps: bool = True
    fov_assumed: float = DEFAULT_FOV
    fov_source: str = "default"
    error: str = ""
    notes: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def _fourcc(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    if v <= 0:
        return ""
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4)).strip()


def _derive_rotation(path, tmp="/tmp/_nv_rot.png"):
    """Work out the rotation by experiment rather than by convention.

    This looks like overkill and is not. ffmpeg carries rotation two ways
    with OPPOSITE signs: the legacy `rotate` tag is clockwise, while the
    display-matrix side data is counter-clockwise, so the same number means
    opposite things depending on which field a given file happens to use.
    Reading either one and trusting the sign gets half of all real files
    upside down - verified here, where a file whose side data says 90 needs
    +90 applied, while a phone file writing -90 needs +90 as well.

    So: ask ffmpeg for frame zero, which it rotates correctly by itself,
    read frame zero through OpenCV with auto-rotation off, and find which
    of the four rotations maps one onto the other. One frame, no guessing,
    right for any convention. Falls back to the probed value if ffmpeg is
    not available."""
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "quiet", "-i", path,
             "-frames:v", "1", "-f", "image2", tmp],
            capture_output=True, timeout=60)
        ref = cv2.imread(tmp)
        if r.returncode != 0 or ref is None:
            return None
        cap = cv2.VideoCapture(path)
        try:
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        except Exception:
            pass
        ok, raw = cap.read()
        cap.release()
        if not ok or raw is None:
            return None
        best, best_err = None, 1e18
        for rot in (0, 90, 180, 270):
            g = apply_rotation(raw, rot)
            if g.shape != ref.shape:
                continue
            err = float(np.abs(g.astype(np.int16)
                               - ref.astype(np.int16)).mean())
            if err < best_err:
                best, best_err = rot, err
        # a correct match is near-identical; anything else means the
        # comparison itself failed and the probed value is safer
        return best if (best is not None and best_err < 12.0) else None
    except Exception:
        return None
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _ffprobe_rotation(path):
    """Container rotation as the file declares it. Used only as a fallback
    when _derive_rotation cannot run; the sign here is the unreliable part,
    which is why it is not the primary path."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_streams", "-select_streams", "v:0", path],
            capture_output=True, text=True, timeout=30).stdout
        js = json.loads(out or "{}")
        st = (js.get("streams") or [{}])[0]
        tags = st.get("tags") or {}
        if "rotate" in tags:
            return int(float(tags["rotate"])) % 360
        for sd in st.get("side_data_list") or []:
            if "rotation" in sd:
                # ffmpeg reports a counter-clockwise display rotation
                return int(round(-float(sd["rotation"]))) % 360
    except Exception:
        pass
    return 0


def probe(path, fov=None, source=None, sample=90) -> VideoInfo:
    """Everything that must be known before a single model is loaded."""
    info = VideoInfo(path=path, ok=False)
    if not os.path.exists(path):
        info.error = "file not found"
        return info
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        info.error = "cannot open (codec or container unsupported by OpenCV)"
        return info
    # Turn OpenCV's own auto-rotation OFF so behaviour does not depend on
    # the build. Rotation is applied here, once, explicitly.
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    except Exception:
        pass
    info.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    info.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    info.fps_nominal = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    info.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    info.codec = _fourcc(cap)

    cap.release()
    derived = _derive_rotation(path)
    cap = cv2.VideoCapture(path)
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    except Exception:
        pass
    if derived is not None:
        rot = derived
        info.notes.append(f"rotation {rot} deg derived by matching frame "
                          f"zero against ffmpeg's own output")
    else:
        rot = 0
        try:
            rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
        except Exception:
            rot = 0
        if rot == 0:
            rot = _ffprobe_rotation(path)
        if rot:
            info.notes.append(f"rotation {rot} deg taken from container "
                              f"metadata; sign conventions differ between "
                              f"writers, so check the first frame")
    info.rotation = rot

    # Walk the timestamps. This is the only way to know the real frame
    # intervals, and whether they are constant.
    ts = []
    n = 0
    while n < sample:
        ok = cap.grab()
        if not ok:
            break
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        ts.append(float(ms))
        n += 1
    cap.release()

    good = [t for t in ts if t > 0]
    if len(good) >= 8:
        d = np.diff(np.array(good, float))
        d = d[(d > 0) & (d < 1000)]
        if len(d) >= 5:
            info.fps_measured = float(1000.0 / np.median(d))
            info.vfr_spread = float(np.std(d) / max(np.mean(d), 1e-6))
            # 12% spread is well above the jitter of a constant-rate file
            # and well below what a genuinely variable one shows.
            info.vfr = info.vfr_spread > 0.12
    else:
        info.has_timestamps = False
        info.notes.append(
            "container reports no frame timestamps; times fall back to "
            "index/fps and may drift")

    if info.fps_nominal <= 0:
        info.fps_nominal = info.fps_measured or 30.0
        info.notes.append("fps missing from container; measured instead")
    eff = info.fps_measured or info.fps_nominal
    info.duration = (info.n_frames / eff) if (info.n_frames and eff) else 0.0

    W, H = info.width, info.height
    if rot in (90, 270):
        W, H = H, W
    info.out_width, info.out_height = W, H
    info.aspect = (W / H) if H else 0.0
    info.portrait = info.aspect < 1.0
    if info.portrait:
        info.notes.append(
            "portrait footage: the road occupies a narrow column, so "
            "detection recall will be lower than on landscape")

    if fov is not None:
        info.fov_assumed, info.fov_source = float(fov), "caller"
    elif source and source in FOV_GUESS:
        info.fov_assumed = FOV_GUESS[source]
        info.fov_source = f"assumed for {source}"
    else:
        info.fov_assumed, info.fov_source = DEFAULT_FOV, "default guess"
        info.notes.append(
            "no field of view given; turn angles scale with this number, "
            "so pass --fov or --source for accurate yaw")
    info.ok = info.width > 0 and info.height > 0
    return info


def apply_rotation(frame, rotation):
    if rotation == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def frames(path, stride=1, max_seconds=None, info=None, scale=None):
    """Yield (index, seconds, frame), rotation already applied.

    `seconds` comes from the container's own timestamp where there is one,
    so it stays correct on variable-rate recordings. It falls back to
    index/fps only when the container carries no timestamps, and probe()
    records that fallback in `notes`."""
    info = info or probe(path)
    if not info.ok:
        raise RuntimeError(info.error or "cannot read video")
    cap = cv2.VideoCapture(path)
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    except Exception:
        pass
    fps = info.fps_measured or info.fps_nominal or 30.0
    i = 0
    last_t = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if info.has_timestamps and ms and ms > 0:
            t = ms / 1000.0
            last_t = t
        else:
            t = i / fps if fps else last_t
        if max_seconds is not None and t > max_seconds:
            break
        if i % stride == 0:
            f = apply_rotation(frame, info.rotation)
            if scale and scale != 1.0:
                f = cv2.resize(f, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
            yield i, t, f
        i += 1
    cap.release()


def letterbox(frame, out_w, out_h, pad=114):
    """Resize preserving aspect, pad the rest. Returns the frame plus the
    transform needed to put boxes back in original coordinates.

    Needed because the models here were each written for one aspect ratio
    and arbitrary footage is not that ratio. Squashing a 21:9 ultrawide
    into a 16:9 input distorts every sign into an ellipse."""
    h, w = frame.shape[:2]
    r = min(out_w / w, out_h / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    im = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((out_h, out_w, 3), pad, np.uint8)
    ox, oy = (out_w - nw) // 2, (out_h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = im
    return canvas, (r, ox, oy)


def unletterbox_box(x, y, w, h, tf, W, H):
    """Boxes measured on a letterboxed frame, back to normalised original."""
    r, ox, oy = tf
    return ((x - ox) / r / W, (y - oy) / r / H, w / r / W, h / r / H)


# ===================================================================== #
#  WHICH WAY IS THE CAMERA POINTING                                     #
# ===================================================================== #
def classify_view(path, n=48, info=None):
    """Judge the camera view from motion, not from the file name.

    Two measurements, both cheap:

    1. A temporal variance map. Whatever is rigidly attached to the camera
       - a bonnet, a dashboard, or the player's own car in a chase view -
       barely changes between frames, while the road rushes past. A large
       low-variance region low in the frame therefore means part of the
       ego vehicle is visible, and WHERE it sits separates a bonnet
       (bottom edge) from a chase car (centred, surrounded by moving road).

    2. The focus of expansion. When a camera moves forward, sparse optical
       flow radiates outward from the point it is heading at. If that point
       is stable and inside the frame, the camera is travelling along its
       own axis - a forward or chase view. If it wanders or falls outside,
       the camera is orbiting or panning, which is a cinematic view and
       means the lane and ego-motion models should not be trusted.

    Returns a dict with the verdict, the evidence, and which model groups
    are meaningful."""
    info = info or probe(path)
    if not info.ok:
        return {"view": VIEW_UNKNOWN, "reason": info.error, "confidence": 0.0,
                "models_ok": VIEW_OK[VIEW_UNKNOWN]}
    small = []
    grays = []
    for i, t, f in frames(path, stride=max(1, (info.n_frames or n * 2) // n),
                          info=info):
        s = cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA)
        small.append(s)
        grays.append(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY))
        if len(small) >= n:
            break
    if len(small) < 6:
        return {"view": VIEW_UNKNOWN, "reason": "too few frames",
                "confidence": 0.0, "models_ok": VIEW_OK[VIEW_UNKNOWN]}

    stack = np.stack(grays).astype(np.float32)
    var = stack.std(0)                                   # 90 x 160
    moving = float((var > 6.0).mean())
    # Finding the ego vehicle needs care. Low variance alone is not
    # enough - a flat stretch of tarmac barely changes either - and an
    # edge-density gate was tried and measured useless here: in generated
    # footage the car's interior is flat fill, so its edge density came
    # out at 0.009 against the road's 0.068, the wrong way round.
    #
    # What does separate them is HOW still. Something bolted to the camera
    # is pixel-identical frame to frame (measured median variance 0.00),
    # while even flat road drifts (1.02, with a 90th percentile of 43).
    # So the test is near-zero variance, not merely low, and the threshold
    # is set relative to the frame's own moving parts so it does not depend
    # on exposure or codec.
    if moving < 0.06:
        return {"view": VIEW_STATIC, "reason": "almost nothing changes",
                "confidence": 0.9, "moving_fraction": round(moving, 4),
                "models_ok": VIEW_OK[VIEW_STATIC]}

    mv = var[var > 6.0]
    rigid_cut = max(0.35, 0.02 * float(np.median(mv)) if len(mv) else 0.6)
    still = (var < rigid_cut).astype(np.uint8)
    H, W = still.shape
    # a rigid blob in the lower half means part of the ego vehicle is in shot
    lower = still[int(H * 0.55):, :]
    nlab, lab, stats, cent = cv2.connectedComponentsWithStats(lower, 8)
    ego_frac, ego_cx, ego_bottom = 0.0, 0.5, 0.0
    if nlab > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        a = float(stats[k, cv2.CC_STAT_AREA])
        if a / lower.size > 0.05:
            ego_frac = a / float(still.size)
            ego_cx = float(cent[k][0]) / W
            ego_bottom = (float(stats[k, cv2.CC_STAT_TOP]
                                + stats[k, cv2.CC_STAT_HEIGHT])
                          / lower.shape[0])

    # focus of expansion from sparse flow between consecutive samples
    foes = []
    for a, b in zip(grays, grays[1:]):
        p0 = cv2.goodFeaturesToTrack(a, 120, 0.02, 6)
        if p0 is None or len(p0) < 12:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None,
                                             winSize=(15, 15), maxLevel=3)
        if p1 is None:
            continue
        g = (st.ravel() == 1)
        A = p0[g].reshape(-1, 2)
        B = p1[g].reshape(-1, 2)
        if len(A) < 12:
            continue
        v = B - A
        mag = np.linalg.norm(v, axis=1)
        keep = mag > 0.4
        if keep.sum() < 10:
            continue
        A, v = A[keep], v[keep]
        # each flow vector points away from the FOE; solve for the point
        # minimising perpendicular distance to all the flow lines
        d = v / np.linalg.norm(v, axis=1, keepdims=True)
        nx, ny = -d[:, 1], d[:, 0]
        M = np.stack([nx, ny], 1)
        rhs = nx * A[:, 0] + ny * A[:, 1]
        try:
            sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
            foes.append(sol)
        except Exception:
            pass
    foe_x = foe_y = float("nan")
    foe_spread = float("inf")
    if len(foes) >= 4:
        F = np.array(foes)
        foe_x, foe_y = float(np.median(F[:, 0])), float(np.median(F[:, 1]))
        foe_spread = float(np.median(np.abs(F - [foe_x, foe_y])).mean() / W)
    inside = (0.0 <= foe_x <= W) and (0.0 <= foe_y <= H)
    stable = foe_spread < 0.18

    ev = {"moving_fraction": round(moving, 4),
          "rigid_fraction": round(float(still.mean()), 4),
          "rigid_cut": round(rigid_cut, 3),
          "ego_blob_fraction": round(ego_frac, 4),
          "ego_blob_centre_x": round(ego_cx, 3),
          "ego_blob_reaches_bottom": round(ego_bottom, 3),
          "foe_x_norm": round(foe_x / W, 3) if foe_x == foe_x else None,
          "foe_y_norm": round(foe_y / H, 3) if foe_y == foe_y else None,
          "foe_stability": (round(foe_spread, 4)
                            if foe_spread != float("inf") else None)}

    if ego_frac > 0.020 and 0.28 < ego_cx < 0.72:
        view, conf, why = (VIEW_CHASE, 0.7,
                           "a large rigid object sits in the middle of the "
                           "lower frame with road moving all around it, "
                           "which is the player's own vehicle seen from "
                           "behind")
    elif inside and stable:
        view, conf, why = (VIEW_FORWARD, 0.8,
                           "flow radiates from a stable point inside the "
                           "frame, so the camera travels along its own axis")
    elif not stable:
        view, conf, why = (VIEW_EXTERNAL, 0.6,
                           "the focus of expansion wanders, so the camera "
                           "is panning or orbiting rather than driving")
    else:
        view, conf, why = (VIEW_EXTERNAL, 0.45,
                           "the camera's heading falls outside the frame")
    return {"view": view, "confidence": conf, "reason": why,
            "models_ok": VIEW_OK[view], **ev}


def _report(info: VideoInfo):
    print(f"{os.path.basename(info.path)}")
    if not info.ok:
        print(f"  UNREADABLE: {info.error}")
        return
    print(f"  {info.width}x{info.height} codec {info.codec or '?'}"
          f"{f' rotate {info.rotation} -> {info.out_width}x{info.out_height}' if info.rotation else ''}")
    print(f"  {info.n_frames} frames, {info.duration:.1f} s, "
          f"fps nominal {info.fps_nominal:.2f} / measured "
          f"{info.fps_measured:.2f}")
    print(f"  {'VARIABLE frame rate' if info.vfr else 'constant frame rate'}"
          f"  (interval spread {info.vfr_spread*100:.1f}%)")
    print(f"  aspect {info.aspect:.3f}"
          f"{' PORTRAIT' if info.portrait else ''}, "
          f"field of view {info.fov_assumed:.0f} deg ({info.fov_source})")
    for nt in info.notes:
        print(f"  note: {nt}")


def selftest(fixtures="out/vtest"):
    """Probe, rotation, timing and view classification.

    Needs the fixtures in out/vtest (made by the 2.0 session). Where a
    fixture is absent the check is reported NOT TESTED rather than
    passed, because a skipped check is not a passing one."""
    import glob
    ok = []
    skipped = []

    # ---- pure functions first: these need no footage at all
    f = np.zeros((100, 200, 3), np.uint8)
    for rot, want in ((0, (100, 200)), (90, (200, 100)), (180, (100, 200)),
                      (270, (200, 100))):
        g = apply_rotation(f, rot)
        ok.append((f"rotate {rot} gives shape {want}",
                   g.shape[:2] == want))
    lb, tf = letterbox(np.zeros((540, 960, 3), np.uint8), 640, 640)
    r, ox, oy = tf
    ok.append((f"letterbox preserves aspect (scale {r:.4f})",
               abs(r - 640 / 960) < 1e-9 and lb.shape[:2] == (640, 640)))
    bx = unletterbox_box(0 * r + ox, 0 * r + oy, 100 * r, 50 * r, tf,
                         960, 540)
    ok.append((f"unletterbox inverts letterbox (x {bx[0]:.3f}, "
               f"w {bx[2]:.4f})",
               abs(bx[0]) < 1e-9 and abs(bx[2] - 100 / 960) < 1e-9))
    ok.append(("a forward view permits lane and ego models",
               "lane" in VIEW_OK[VIEW_FORWARD]
               and "egomotion" in VIEW_OK[VIEW_FORWARD]))
    ok.append(("a chase view permits objects but NOT lane geometry",
               "objects" in VIEW_OK[VIEW_CHASE]
               and "lane" not in VIEW_OK[VIEW_CHASE]))
    ok.append(("an external view permits no ego geometry",
               "egomotion" not in VIEW_OK[VIEW_EXTERNAL]))
    i = probe("does_not_exist.mp4")
    ok.append((f"a missing file reports a reason, not a crash "
               f"({i.error})", i.ok is False and bool(i.error)))

    # ---- fixture-backed checks
    cases = {"forward.mp4": VIEW_FORWARD, "chase.mp4": VIEW_CHASE,
             "static.mp4": VIEW_STATIC}
    ref = None
    fp = os.path.join(fixtures, "forward.mp4")
    if os.path.exists(fp):
        cap = cv2.VideoCapture(fp)
        okf, ref = cap.read()
        cap.release()
    for name, want in cases.items():
        p = os.path.join(fixtures, name)
        if not os.path.exists(p):
            skipped.append(f"view of {name}")
            continue
        got = classify_view(p)["view"]
        ok.append((f"{name} classified as {want} (got {got})", got == want))

    pp = os.path.join(fixtures, "portrait.mp4")
    if os.path.exists(pp) and ref is not None:
        inf = probe(pp)
        first = None
        for _, _, fr in frames(pp, info=inf):
            first = fr
            break
        if first is not None and first.shape == ref.shape:
            err = float(np.abs(first.astype(np.int16)
                               - ref.astype(np.int16)).mean())
            ok.append((f"a rotated clip is delivered upright "
                       f"(mean abs diff {err:.3f} vs the known original)",
                       err < 1.0))
        else:
            ok.append(("a rotated clip is delivered upright",
                       first is not None
                       and first.shape[:2] == ref.shape[:2]))
    else:
        skipped.append("rotation correction (needs portrait.mp4)")

    vp = os.path.join(fixtures, "vfr.mp4")
    if os.path.exists(vp):
        inf = probe(vp)
        ok.append((f"variable frame rate detected "
                   f"(interval spread {inf.vfr_spread*100:.0f}%)", inf.vfr))
    else:
        skipped.append("variable-frame-rate detection (needs vfr.mp4)")

    for msg, good in ok:
        print(f"   [{'ok' if good else 'FAIL'}] {msg}")
    for msg in skipped:
        print(f"   [NOT TESTED] {msg}")
    n = sum(1 for _, g in ok if g)
    print(f"{n}/{len(ok)} video checks passed"
          + (f", {len(skipped)} NOT TESTED" if skipped else ""))
    return n == len(ok)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "selftest":
        raise SystemExit(0 if selftest() else 1)
    if cmd == "probe":
        for p in sys.argv[2:]:
            _report(probe(p))
    elif cmd == "view":
        for p in sys.argv[2:]:
            r = classify_view(p)
            print(f"{os.path.basename(p)}: {r['view']} "
                  f"(confidence {r['confidence']})")
            print(f"  because {r['reason']}")
            print(f"  meaningful models: {', '.join(r['models_ok'])}")
            for k, v in r.items():
                if k not in ("view", "confidence", "reason", "models_ok"):
                    print(f"  {k}: {v}")
