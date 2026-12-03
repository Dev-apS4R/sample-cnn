"""
drivegen - a synthetic dash-cam drive with known ground truth.

Without this there is no way to say whether the system works. Real footage
would be better and there is none available to this build, but real footage
has a worse problem for testing: it is unlabelled, so "it found a stop sign"
cannot be distinguished from "it hallucinated a stop sign" without someone
watching the whole clip. Here the answers are known by construction - which
sign stood where, what the signal was showing at each second, exactly when
and how far the car turned - so every stage can be scored instead of
eyeballed, including the rules engine, which is otherwise untestable.

The camera is an ordinary pinhole: u = f*X/Z + cx. The road, the markings,
the roadside and every sign are quads in a world frame, projected through
it. Turning the car rotates the world about the camera, so the yaw the
ego-motion module has to recover is a number this file chose, and the
comparison between the two is the test.
"""
import json
import os

import cv2
import numpy as np

from . import lightgen as LG
from . import scenegen as SX
from . import signgen as SG

LANE_W = 3.5
ROAD_W = 7.2


class Camera:
    def __init__(self, w, h, hfov=95.0, cam_h=1.25):
        self.w, self.h = w, h
        self.f = (w / 2.0) / np.tan(np.deg2rad(hfov) / 2.0)
        self.cx, self.cy = w / 2.0, h * 0.52
        self.cam_h = cam_h

    def project(self, P):
        """P: (...,3) in camera frame, Z forward, Y down, X right."""
        P = np.asarray(P, np.float64)
        Z = np.maximum(P[..., 2], 1e-3)
        u = self.f * P[..., 0] / Z + self.cx
        v = self.f * P[..., 1] / Z + self.cy
        return np.stack([u, v], -1), Z


class Path:
    """A centreline built from straight runs and constant-radius turns."""

    def __init__(self):
        self.seg = []

    def straight(self, metres):
        self.seg.append(("s", float(metres)))
        return self

    def turn(self, degrees, radius=12.0):
        self.seg.append(("t", float(degrees), float(radius)))
        return self

    def build(self, step=0.25):
        x, z, th = 0.0, 0.0, 0.0            # th: heading, 0 = +Z
        pts, hdg, s = [(x, z)], [th], [0.0]
        dist = 0.0
        for seg in self.seg:
            if seg[0] == "s":
                n = max(1, int(seg[1] / step))
                for _ in range(n):
                    x += step * np.sin(th); z += step * np.cos(th)
                    dist += step
                    pts.append((x, z)); hdg.append(th); s.append(dist)
            else:
                deg, R = seg[1], seg[2]
                arc = abs(np.deg2rad(deg)) * R
                n = max(2, int(arc / step))
                dth = np.deg2rad(deg) / n
                for _ in range(n):
                    th += dth
                    x += step * np.sin(th); z += step * np.cos(th)
                    dist += step
                    pts.append((x, z)); hdg.append(th); s.append(dist)
        return (np.array(pts), np.array(hdg), np.array(s))


def world_at(pts, hdg, s, dist, lateral=0.0, height=0.0):
    """A point `lateral` metres right of the centreline at arc length
    `dist`, `height` metres above the road."""
    i = int(np.clip(np.searchsorted(s, dist), 0, len(s) - 1))
    x, z = pts[i]
    th = hdg[i]
    nx, nz = np.cos(th), -np.sin(th)        # right-hand normal
    return np.array([x + nx * lateral, -height, z + nz * lateral])


def to_cam(P, cam_xz, cam_th, cam_h):
    """World (x, y, z) -> camera frame."""
    P = np.asarray(P, np.float64)
    dx = P[..., 0] - cam_xz[0]
    dz = P[..., 2] - cam_xz[1]
    c, sn = np.cos(-cam_th), np.sin(-cam_th)
    X = dx * c + dz * sn
    Z = -dx * sn + dz * c
    Y = P[..., 1] + cam_h
    return np.stack([X, Y, Z], -1)


def draw_quad(frame, cam, corners_cam, rgba, zbuf=None):
    """Warp an RGBA image onto a projected quad, with simple occlusion by
    distance order handled by the caller."""
    if np.any(corners_cam[:, 2] < 0.6):
        return
    uv, Z = cam.project(corners_cam)
    if (uv[:, 0].max() < -80 or uv[:, 0].min() > cam.w + 80 or
            uv[:, 1].max() < -80 or uv[:, 1].min() > cam.h + 80):
        return
    h, w = rgba.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    dst = uv.astype(np.float32)
    if cv2.contourArea(dst.reshape(-1, 1, 2).astype(np.float32)) < 6:
        return
    try:
        M = cv2.getPerspectiveTransform(src, dst)
    except cv2.error:
        return
    warp = cv2.warpPerspective(rgba, M, (cam.w, cam.h),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0, 0, 0, 0))
    a = warp[:, :, 3:4].astype(np.float32) / 255.0
    frame[:] = (frame * (1 - a) + warp[:, :, :3] * a).astype(np.uint8)


def ground(frame, cam, pts, hdg, s, d0, cam_xz, cam_th, cam_h, rng):
    """Road surface and markings, drawn far to near."""
    far = 95.0
    steps = np.arange(d0 + 1.0, d0 + far, 2.0)
    quads = []
    for a, b in zip(steps, steps[1:]):
        pa_l = world_at(pts, hdg, s, a, -ROAD_W / 2)
        pa_r = world_at(pts, hdg, s, a, ROAD_W / 2)
        pb_l = world_at(pts, hdg, s, b, -ROAD_W / 2)
        pb_r = world_at(pts, hdg, s, b, ROAD_W / 2)
        P = to_cam(np.stack([pb_l, pb_r, pa_r, pa_l]), cam_xz, cam_th, cam_h)
        if np.any(P[:, 2] < 0.5):
            continue
        uv, _ = cam.project(P)
        quads.append((b, uv.astype(np.int32)))
    for _, q in sorted(quads, key=lambda x: -x[0]):
        cv2.fillConvexPoly(frame, q, (58, 58, 60), cv2.LINE_AA)
    # dashes down the centre, and solid edges
    for off, dash, col in ((0.0, True, (232, 234, 236)),
                           (-ROAD_W / 2 + 0.25, False, (225, 228, 230)),
                           (ROAD_W / 2 - 0.25, False, (225, 228, 230))):
        a = d0 + 1.0
        while a < d0 + far:
            L = 3.0 if dash else 2.0
            if dash and (int(a / 6.0) % 2 == 1):
                a += L
                continue
            p0 = world_at(pts, hdg, s, a, off - 0.09)
            p1 = world_at(pts, hdg, s, a, off + 0.09)
            p2 = world_at(pts, hdg, s, a + L, off + 0.09)
            p3 = world_at(pts, hdg, s, a + L, off - 0.09)
            P = to_cam(np.stack([p0, p1, p2, p3]), cam_xz, cam_th, cam_h)
            if np.all(P[:, 2] > 0.6):
                uv, _ = cam.project(P)
                cv2.fillConvexPoly(frame, uv.astype(np.int32), col, cv2.LINE_AA)
            a += L + (3.0 if dash else 0.0)


def sky(frame, cam, rng, horizon_v):
    h, w = frame.shape[:2]
    top = np.array([188, 162, 128], np.float32)
    bot = np.array([228, 220, 208], np.float32)
    hv = int(np.clip(horizon_v, 1, h - 1))
    g = np.linspace(0, 1, hv, dtype=np.float32)[:, None, None]
    frame[:hv] = (top * (1 - g) + bot * g).astype(np.uint8)
    frame[hv:] = (92, 96, 92)


def scenery(frame, cam, pts, hdg, s, d0, cam_xz, cam_th, cam_h, props):
    items = []
    for p in props:
        if not (d0 - 4 < p["d"] < d0 + 110):
            continue
        base = world_at(pts, hdg, s, p["d"], p["lat"], p["h0"])
        topP = world_at(pts, hdg, s, p["d"], p["lat"], p["h0"] + p["hh"])
        half = p["ww"] / 2.0
        th = hdg[int(np.clip(np.searchsorted(s, p["d"]), 0, len(s) - 1))]
        nx, nz = np.cos(th), -np.sin(th)
        corners = np.stack([
            [topP[0] - nx * half, topP[1], topP[2] - nz * half],
            [topP[0] + nx * half, topP[1], topP[2] + nz * half],
            [base[0] + nx * half, base[1], base[2] + nz * half],
            [base[0] - nx * half, base[1], base[2] - nz * half]])
        P = to_cam(corners, cam_xz, cam_th, cam_h)
        items.append((float(P[:, 2].mean()), P, p["img"]))
    for _, P, img in sorted(items, key=lambda x: -x[0]):
        draw_quad(frame, cam, P, img)


def hud_overlay(frame, rng, t):
    """A game HUD: minimap, speedometer, a gear readout.

    This exists to test the static-region learner. Game capture has
    furniture burnt into fixed pixels, and the previous build's answer to
    that was to blank the bottom 45% of the frame - which also threw away
    every sign you drive close to. The learner finds boxes that never move
    across the whole clip instead, and the only way to know it works is to
    give it some."""
    h, w = frame.shape[:2]
    # minimap, bottom left
    cx, cy, r = int(w * 0.085), int(h * 0.845), int(h * 0.105)
    cv2.circle(frame, (cx, cy), r, (28, 30, 34), -1)
    cv2.circle(frame, (cx, cy), r, (210, 210, 210), 2)
    cv2.circle(frame, (cx, cy), int(r * 0.55), (70, 170, 90), 1)
    cv2.line(frame, (cx, cy - r + 4), (cx, cy + r - 4), (90, 95, 105), 1)
    cv2.line(frame, (cx - r + 4, cy), (cx + r - 4, cy), (90, 95, 105), 1)
    tri = np.array([[cx, cy - 7], [cx - 5, cy + 5], [cx + 5, cy + 5]], np.int32)
    cv2.fillConvexPoly(frame, tri, (60, 220, 240))
    # a fixed red blip, which is exactly the sort of thing a colour
    # proposal stage reports as a sign every single frame
    cv2.circle(frame, (cx + int(r * 0.45), cy - int(r * 0.35)),
               max(3, r // 9), (40, 40, 225), -1)
    # speed / gear, bottom right
    cv2.rectangle(frame, (int(w * 0.86), int(h * 0.88)),
                  (int(w * 0.985), int(h * 0.96)), (24, 26, 30), -1)
    cv2.putText(frame, f"{int(40 + 25 * abs(np.sin(t * 0.4)))} km/h",
                (int(w * 0.868), int(h * 0.935)),
                cv2.FONT_HERSHEY_SIMPLEX, h / 1100.0, (225, 228, 232), 1,
                cv2.LINE_AA)
    cv2.putText(frame, "D3", (int(w * 0.80), int(h * 0.935)),
                cv2.FONT_HERSHEY_SIMPLEX, h / 900.0, (240, 200, 90), 2,
                cv2.LINE_AA)
    return frame


def make_drive(out_mp4, out_json, seed=7, fps=25, w=960, h=540,
               hfov=95.0, verbose=True, game=False):
    """A scripted drive with a known answer sheet.

    game=True renders it the way a driving game does - the project's own
    BeamNG sign textures, flat engine lighting, a burnt-in HUD - so the
    GTA V and BeamNG cases can be tested without a capture to hand."""
    rng = np.random.default_rng(seed)
    cam = Camera(w, h, hfov=hfov)

    path = (Path().straight(70).turn(-90, 14).straight(80)
            .turn(90, 16).straight(60).turn(-90, 13).straight(70))
    pts, hdg, s = path.build()
    total_len = s[-1]

    # ---- speed profile: cruise, stop at the signal, pull away ----------
    dt = 1.0 / fps
    truth_stops = []
    v, d = 0.0, 0.0
    prof = []
    t = 0.0
    stop_at = 140.0            # metres: the signal junction
    HOLD_S = 3.5
    holding = False
    held = 0.0
    t_stop0 = None
    while d < total_len - 4.0 and t < 150:
        target = 11.0
        if stop_at - 30 < d < stop_at:
            target = 2.2
        # Hold on a FLAG, not on a distance window. Decelerating from 2.2 m/s
        # covers about half a metre, so a 0.4 m window was escaped before the
        # car had actually stopped and the "stop" lasted 0.28 s - which made
        # the whole red-light test meaningless.
        if not holding and d >= stop_at and held < HOLD_S:
            holding = True
            t_stop0 = t
        if holding:
            target = 0.0
            if v < 0.08:
                held += dt
            if held >= HOLD_S:
                holding = False
        v += np.clip(target - v, -7.0 * dt, 3.2 * dt)
        v = max(0.0, v)
        d += v * dt
        prof.append((t, d, v))
        t += dt
    truth_stops = ([round(t_stop0, 2), round(t_stop0 + held, 2)]
                   if t_stop0 is not None else [])
    # the signal goes green once the car has waited, so the drive is CLEAN
    # at the light and the only planted violation is the prohibited turn
    green_t = (t_stop0 + HOLD_S * 0.72) if t_stop0 is not None else 1e9

    # ---- what stands beside the road ------------------------------------
    plan = [
        (28.0, "speed_limit", "IN", 40),
        (52.0, "pedestrian_crossing", "IN", None),
        (62.0, "no_left_turn", "IN", None),       # and the car turns LEFT
        (118.0, "school_ahead", "IN", None),
        (132.0, "stop", "IN", None),
        (196.0, "speed_limit", "IN", 60),
        # The turn after this sign is a LEFT one (the path turns left at
        # 257 m), so a compulsory-RIGHT sign here would be a second, real
        # violation - which it was, and the system correctly found it while
        # the answer sheet called it a false alarm. The answer sheet was
        # wrong. The drive is now clean apart from ONE planted fault, which
        # makes the absence of any other finding a meaningful test.
        (214.0, "turn_left_ahead", "IN", None),
        (248.0, "narrow_road", "IN", None),
        (262.0, "no_u_turn", "EU", None),
        (300.0, "roundabout_ahead", "IN", None),
        (318.0, "cattle", "IN", None),
    ]
    truth_signs, props = [], []
    for d_, name, region, val in plan:
        if d_ > total_len - 12:
            continue
        face = None
        if game:
            sw = SX.seawoods_pool().get(name)
            if sw:
                want = [im for v, im in sw if val is None or v == val]
                if want:
                    face = want[int(rng.integers(len(want)))].copy()
                    meta = {"name": name, "plate": "seawoods"}
        if face is None:
            face, meta = SG.render(name, rng=rng, region=region, value=val)
        if not game:
            face = SX.age_face(face, rng)
        face = SX.mount(face, rng)
        ww = 0.95 if meta["plate"] != "rect" else 1.25
        hh = ww * face.shape[0] / face.shape[1]
        props.append({"d": d_, "lat": 4.4, "h0": 0.1, "ww": ww, "hh": hh,
                      "img": face})
        truth_signs.append({"name": name, "region": region, "value": val,
                            "at_m": d_})

    # ---- the signal at the junction -------------------------------------
    sig_d = stop_at + 6.0
    lamps = {}
    for state in ("red", "green"):
        lamps[state] = LG.head(np.random.default_rng(11), state)
    truth_lights = []

    # ---- trees and walls, so the background is not empty -----------------
    for i in range(70):
        d_ = float(rng.uniform(5, total_len))
        side = -1 if rng.random() < 0.5 else 1
        img = np.zeros((96, 72, 4), np.uint8)
        col = (int(rng.integers(20, 60)), int(rng.integers(70, 140)),
               int(rng.integers(20, 70)))
        cv2.ellipse(img, (36, 36), (34, 34), 0, 0, 360, (*col, 255), -1)
        cv2.rectangle(img, (30, 60), (42, 96), (40, 52, 72, 255), -1)
        props.append({"d": d_, "lat": side * float(rng.uniform(5.5, 11.0)),
                      "h0": 0.0, "ww": 2.4, "hh": 3.2, "img": img})

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_mp4, fourcc, fps, (w, h))
    truth_turns = []
    last_h = hdg[0]
    acc = 0.0
    seg_start = None

    for i, (t, d, v) in enumerate(prof):
        idx = int(np.clip(np.searchsorted(s, d), 0, len(s) - 1))
        cam_xz = pts[idx]
        cam_th = hdg[idx]
        dth = np.rad2deg(((cam_th - last_h + np.pi) % (2 * np.pi)) - np.pi)
        last_h = cam_th
        if abs(dth) > 0.12:
            if seg_start is None:
                seg_start, acc = t, 0.0
            acc += dth
        else:
            if seg_start is not None and abs(acc) > 20:
                truth_turns.append({"t_start": round(seg_start, 2),
                                    "t_end": round(t, 2),
                                    "degrees": round(-acc, 1)})
            seg_start, acc = None, 0.0

        frame = np.zeros((h, w, 3), np.uint8)
        sky(frame, cam, rng, cam.cy)
        ground(frame, cam, pts, hdg, s, d, cam_xz, cam_th, cam.cam_h, rng)
        scenery(frame, cam, pts, hdg, s, d, cam_xz, cam_th, cam.cam_h, props)

        # the signal: red until the car has waited, then green. Keyed on
        # TIME, not on distance - keying it on distance meant the light was
        # still red at the instant the car pulled away, which would have
        # scored a correct stop as a red-light run.
        state = "red" if t < green_t else "green"
        if sig_d - 4 < d + 95 and d < sig_d + 3:
            img = lamps[state]
            base = world_at(pts, hdg, s, sig_d, 3.4, 3.1)
            topP = world_at(pts, hdg, s, sig_d, 3.4, 4.05)
            th = hdg[int(np.clip(np.searchsorted(s, sig_d), 0, len(s) - 1))]
            nx, nz = np.cos(th), -np.sin(th)
            half = 0.95 * img.shape[1] / img.shape[0] * 0.5
            corners = np.stack([
                [topP[0] - nx * half, topP[1], topP[2] - nz * half],
                [topP[0] + nx * half, topP[1], topP[2] + nz * half],
                [base[0] + nx * half, base[1], base[2] + nz * half],
                [base[0] - nx * half, base[1], base[2] - nz * half]])
            P = to_cam(corners, cam_xz, cam_th, cam.cam_h)
            if P[:, 2].min() > 0.8:
                draw_quad(frame, cam, P, img)
                truth_lights.append((round(t, 2), state))

        # a little camera shake and a windscreen, so it is not sterile
        if i % 3 == 0:
            M = np.float32([[1, 0, rng.normal(0, 0.6)],
                            [0, 1, rng.normal(0, 0.6)]])
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        r2 = np.random.default_rng(1000 + i)
        if game:
            frame = SX.game_render(frame, r2)
            if v > 0.5:
                frame = SX.motion_blur(frame, max(2, int(v * 0.25)), 0.0)
            frame = hud_overlay(frame, r2, t)
        else:
            frame = SX.sensor(frame, r2)
            if v > 0.5:
                frame = SX.motion_blur(frame, max(2, int(v * 0.35)), 0.0)
        vw.write(frame)
    vw.release()

    spans = []
    for t, st in truth_lights:
        if spans and spans[-1]["state"] == st:
            spans[-1]["t_end"] = t
        else:
            spans.append({"state": st, "t_start": t, "t_end": t})

    truth = {"video": os.path.basename(out_mp4), "fps": fps, "game": bool(game),
             "duration": round(len(prof) / fps, 2),
             "signs": truth_signs, "turns": truth_turns,
             "stops": truth_stops, "light_spans": spans,
             "expected_violations": [
                 "prohibited_turn (no_left_turn at 62 m, then a left turn)"],
             "intended_clean": [
                 "stopped at the STOP sign (132 m) and at the red light",
                 "followed the compulsory-left sign at 214 m",
                 "made no U-turn after the no-U-turn sign at 262 m"],
             "path_len_m": round(float(total_len), 1)}
    json.dump(truth, open(out_json, "w"), indent=1)
    if verbose:
        print(f"{out_mp4}  {len(prof)} frames @ {fps}fps "
              f"({len(prof)/fps:.1f}s), {w}x{h}")
        print(f"ground truth -> {out_json}")
        print(f"  signs {len(truth_signs)}  turns {len(truth_turns)}  "
              f"stops {len(truth_stops)//2}  light spans {len(spans)}")
    return truth


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    game = "--game" in sys.argv
    o = args[0] if args else ("out/game_drive.mp4" if game
                              else "out/test_drive.mp4")
    make_drive(o, os.path.splitext(o)[0] + "_truth.json", game=game)
