"""
autodrive - perception and control joined up, and made to prove itself.

Offline accuracy numbers do not tell you whether a driving model drives.
A model can have a 10 cm mean cross-track error on held-out frames and
still leave the road in twenty seconds, because held-out frames are
independent and driving is not: every steering command changes the next
frame the model sees. That feedback is precisely what behaviour cloning
gets wrong and what the metrics hide.

So the test here is closed loop. A road is generated, the car is dropped
on it badly placed and badly aimed, and then:

    render the view from where the car actually is
        -> DriveNet reads the lane out of those pixels
            -> Stanley turns that into a steering angle
                -> the kinematic model moves the car
                    -> render the view from where it now is

with nothing feeding the controller except the network's own output. If
there is a flaw anywhere in the chain - a sign error, a bad scale, a
perception bias - the car drives off and the lap fails. It cannot be
papered over.

    python -m nv.autodrive loop          closed-loop laps, pass or fail
    python -m nv.autodrive park          closed-loop parking
    python -m nv.autodrive video IN OUT  annotate real footage
"""
import math
import os
import sys
import time

import cv2
import numpy as np

from . import drivedata as DD
from .control import (ParkingManager, Vehicle, stanley, target_speed,
                      throttle_brake)
from .drivegen import Camera, Path, to_cam, world_at

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")


# ===================================================================== #
#  A WORLD THE CAR CAN DRIVE AROUND                                     #
# ===================================================================== #
class Track:
    """A closed-ish route plus the ability to render the view from any
    pose on it, and to say where the lane centre is at that pose - which
    is the ground truth the closed-loop run is scored against.

    A note on frames, because getting this wrong cost a whole debugging
    round. The renderer works in (x, z) with a heading whose forward
    vector is (sin th, cos th), so increasing th turns RIGHT. control.py's
    kinematic model works in (x, y) with forward (cos phi, sin phi), so
    increasing phi turns LEFT. The two are related by phi = pi/2 - th and
    they have OPPOSITE handedness.

    The first closed-loop run integrated the car in one frame and rendered
    it in the other. Perception was reading the lane to within 5 cm and
    the car still left the road inside 5 m, because it was driving at
    ninety degrees to the road it could see perfectly. Nothing in the
    offline metrics could have caught that - which is the argument for
    closed-loop testing in one line."""

    def __init__(self, seed=0, length=600):
        self.rng = np.random.default_rng(seed)
        p = Path()
        p.straight(float(self.rng.uniform(25, 45)))
        for _ in range(9):
            R = float(self.rng.uniform(22, 110))
            sgn = 1 if self.rng.random() < 0.5 else -1
            p.turn(sgn * float(self.rng.uniform(35, 95)), R)
            p.straight(float(self.rng.uniform(12, 45)))
        self.pts, self.hdg, self.s = p.build()
        self.total = float(self.s[-1])
        self.cam = Camera(DD.IN_W * 2, DD.IN_H * 2, hfov=88.0, cam_h=1.25)
        self.dseed = int(self.rng.integers(0, 2 ** 31 - 1))

    def nearest(self, x, z):
        """-> (station along the route, lateral offset, lane heading)."""
        d = np.hypot(self.pts[:, 0] - x, self.pts[:, 1] - z)
        i = int(np.argmin(d))
        th = float(self.hdg[i])
        nx, nz = math.cos(th), -math.sin(th)
        off = (x - self.pts[i, 0]) * nx + (z - self.pts[i, 1]) * nz
        return float(self.s[i]), float(off), th

    def view(self, pose, rng=None, game=False):
        """Render what the camera sees from (x, z, heading)."""
        rng = rng or self.rng
        x, z, th = pose
        w, h = self.cam.w, self.cam.h
        frame = np.zeros((h, w, 3), np.uint8)
        DD._sky_ground(frame, self.cam, rng)
        st, _, _ = self.nearest(x, z)
        DD._draw_road(frame, self.cam, self.pts, self.hdg, self.s,
                      max(0.0, st - 2.0), (x, z), th, self.cam.cam_h, rng)
        DD._roadside(frame, self.cam, self.pts, self.hdg, self.s,
                     max(0.0, st - 2.0), (x, z), th, self.cam.cam_h, rng, n=14)
        from . import scenegen as SX
        if game:
            return SX.game_render(frame, np.random.default_rng(self.dseed))
        fixed = np.random.default_rng(self.dseed)
        return SX.sensor(SX.light_and_weather(frame, fixed), fixed)


# ===================================================================== #
#  CLOSED LOOP: LANE KEEPING                                            #
# ===================================================================== #
def closed_loop(laps=1, seeds=(0, 1, 2, 3), dt=0.08, game=False,
                save=None, verbose=True):
    """Drive the track using nothing but the network's own output.

    A run fails the moment the car leaves the road surface, which is the
    honest bar: not 'the loss went down' but 'it stayed on the road'."""
    from .drivenet import Driver
    drv = Driver()
    veh = Vehicle()
    results = []
    writer = None
    for seed in seeds:
        trk = Track(seed=seed)
        rng = np.random.default_rng(1000 + seed)
        # start badly: off centre, aimed wrong. A cloned policy has never
        # seen this; a feedback law does not care.
        st0 = 3.0
        i = int(np.searchsorted(trk.s, st0))
        th_lane = float(trk.hdg[i])
        e0 = float(rng.uniform(-1.3, 1.3))
        psi0 = float(rng.uniform(-0.22, 0.22))
        nx, nz = math.cos(th_lane), -math.sin(th_lane)
        # the car is tracked in the KINEMATIC frame (phi = pi/2 - th) and
        # converted only when something needs to be drawn
        pose = (float(trk.pts[i, 0] + nx * e0), float(trk.pts[i, 1] + nz * e0),
                math.pi / 2 - (th_lane + psi0))
        v = 6.0
        worst = 0.0
        off_hist = []
        dist = 0.0
        steps = 0
        failed_at = None
        target = trk.total * laps - 12.0
        while dist < target and steps < 6000:
            frame = trk.view((pose[0], pose[1], math.pi / 2 - pose[2]),
                             rng, game=game)
            r = drv(frame)
            # control: the network's numbers, nothing else
            he = r["psi"]
            steer = stanley(r["e"], he, v, max_steer=veh.max_steer)
            vt = target_speed(r["kappa"], r["free"], v_max=11.0)
            thr, brk = throttle_brake(v, vt)
            v += (thr * 3.0 - brk * 5.0) * dt
            v = float(np.clip(v, 1.0, 16.0))
            pose = veh.step(pose, v, steer, dt)
            dist += v * dt
            steps += 1
            _, off, _ = trk.nearest(pose[0], pose[1])
            off_hist.append(abs(off))
            worst = max(worst, abs(off))
            if save and writer is None:
                os.makedirs(OUT, exist_ok=True)
                writer = cv2.VideoWriter(
                    save, cv2.VideoWriter_fourcc(*"mp4v"), 1 / dt,
                    (trk.cam.w, trk.cam.h))
            if writer is not None and seed == seeds[0]:
                _hud(frame, r, steer, v, vt, off)
                writer.write(frame)
            if abs(off) > DD.ROAD_W / 2:
                failed_at = dist
                break
        ok = failed_at is None
        results.append({"seed": seed, "ok": ok, "dist": dist,
                        "worst": worst,
                        "mean": float(np.mean(off_hist)) if off_hist else 0.0,
                        "e0": e0, "psi0": psi0})
        if verbose:
            tag = "COMPLETED" if ok else f"LEFT ROAD at {failed_at:.0f} m"
            print(f"  seed {seed}: start {e0:+.2f} m / "
                  f"{math.degrees(psi0):+.0f} deg -> {tag}  "
                  f"{dist:.0f} m driven, mean offset "
                  f"{results[-1]['mean']:.2f} m, worst {worst:.2f} m")
    if writer is not None:
        writer.release()
    n_ok = sum(r["ok"] for r in results)
    if verbose:
        print(f"\n  {n_ok}/{len(results)} laps completed without leaving "
              f"the road"
              f"{'  (game-rendered)' if game else ''}")
    return results


def _hud(frame, r, steer, v, vt, true_off):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 92), (16, 16, 18), -1)
    put = lambda s, x, y, c=(215, 215, 215): cv2.putText(
        frame, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, c, 1, cv2.LINE_AA)
    put(f"offset  {r['e']:+.2f} m   (true {true_off:+.2f})", 12, 24)
    put(f"heading {math.degrees(r['psi']):+5.1f} deg", 12, 46)
    put(f"bend    {r['kappa']:+.4f} 1/m", 12, 68)
    put(f"steer   {math.degrees(steer):+5.1f} deg", 300, 24, (120, 200, 255))
    put(f"speed   {v:4.1f} -> {vt:4.1f} m/s", 300, 46, (120, 200, 255))
    put(f"clear   {r['free']:4.1f} m", 300, 68, (120, 200, 255))
    # a steering bar
    cx = w - 150
    cv2.line(frame, (cx - 90, 44), (cx + 90, 44), (70, 70, 80), 2)
    px = int(cx + np.clip(steer / 0.61, -1, 1) * 90)
    cv2.line(frame, (px, 30), (px, 58), (90, 220, 140), 4)


# ===================================================================== #
#  CLOSED LOOP: PARKING                                                 #
# ===================================================================== #
def _bay_estimate(obs, lat):
    """Weighted mean of the bay's position, in world coordinates.

    Weight is 1/range^2: a bay twice as far away is half as many pixels
    tall, so its range estimate degrades accordingly.

    A fit of observed range against odometry was tried here, on the idea
    that the range head's shrinkage toward the middle of its training
    range is affine and so cancels over a baseline. It did not pay: the
    recovered slope divides into the answer, short baselines made that
    division noisy, and the median error went from 1.35 m to 2.50 m. The
    bias is not clean enough to invert. Recorded because the negative
    result is the useful part - the limit here is the measurement, not
    the estimator."""
    ws = sum(w for w, _, _ in obs)
    return (sum(w * x for w, x, _ in obs) / max(ws, 1e-9),
            sum(w * z for w, _, z in obs) / max(ws, 1e-9))


def park_loop(trials=8, verbose=True, dt=0.12):
    """Approach a bay, watching it the whole way, then park.

    The first version planned once from a single frame and then drove the
    plan blind. It scored 0/8, and the reason is visible in the numbers: a
    bay 10 m away is a few pixels tall in a forward camera, so the range
    estimate was 3 m out, and a 3 m error in an open-loop plan is a 3 m
    error on the ground. Nothing recovers it.

    So the bay is tracked instead. Each frame the network's estimate is
    converted into WORLD coordinates and folded into a running average,
    which is the cheap form of the Kalman tracking production parking
    systems use. The car drives toward it, the estimate sharpens as the
    bay grows in the image, and only when the bay is close - where the
    measurement is actually good - does it commit to the manoeuvre.

    Worth being plain about a limitation: published parking-slot detectors
    report over 99% on the ps2.0 benchmark, but those read a bird's-eye
    view stitched from four fisheye cameras covering a 10 m square. This
    has one forward camera, because that is what a GTA V or BeamNG
    recording gives you. The two numbers are not comparable."""
    from .drivenet import Driver
    drv = Driver()
    veh = Vehicle()
    ok = 0
    rows = []
    for t in range(trials):
        rng = np.random.default_rng(5000 + t)
        sc = DD.ParkScene(rng)
        pose = (float(rng.uniform(-0.8, 0.8)), 0.0,
                math.pi / 2 + float(rng.uniform(-0.12, 0.12)))  # kinematic
        obs = []                  # (weight, world x, world z)
        n_obs = 0
        travelled = 0.0
        committed = False
        mgr = ParkingManager(veh, speed=1.0)
        kind = None
        steps = 0
        while steps < 1400:
            th_r = math.pi / 2 - pose[2]                   # render frame
            frame = sc.view((pose[0], pose[1], th_r))
            r = drv(frame)
            if not committed:
                if r["slot_conf"] > 0.5:
                    fx, fz = math.sin(th_r), math.cos(th_r)
                    rx, rz = math.cos(th_r), -math.sin(th_r)
                    obs.append((1.0 / max(1.0, r["slot_y"]) ** 2,
                                pose[0] + rx * r["slot_x"] + fx * r["slot_y"],
                                pose[1] + rz * r["slot_x"] + fz * r["slot_y"]))
                    n_obs += 1
                    kind = ("perpendicular"
                            if abs(r["slot_a"]) > math.pi / 4 else "parallel")
                if n_obs >= 4:
                    bx, bz = _bay_estimate(obs, None)
                    fx, fz = math.sin(th_r), math.cos(th_r)
                    rx, rz = math.cos(th_r), -math.sin(th_r)
                    dx, dz = bx - pose[0], bz - pose[1]
                    along = dx * fx + dz * fz
                    across = dx * rx + dz * rz
                    if along < 0.5:
                        break                      # driven past it
                    if along < 7.5 and n_obs >= 6:
                        mgr.start(across, along, 0.0,
                                  kind or "perpendicular")
                        committed = True
                        continue
                pose = veh.step(pose, 1.6, 0.0, dt)
                travelled += 1.6 * dt
                steps += 1
                if travelled > sc.ahead + 16:
                    break
                continue
            cmd = mgr.update(1.0 * dt)
            if cmd["done"]:
                break
            pose = veh.step(pose, cmd["gear"] * cmd["speed"], cmd["steer"], dt)
            steps += 1

        ex, ez = sc.entrance()
        side = sc.side
        if kind == "parallel":
            want = (ex, ez)
        else:
            want = (ex + side * 2.6, ez)
        err = math.hypot(pose[0] - want[0], pose[1] - want[1])
        good = err < 0.75 and committed
        ok += good
        rows.append(err)
        if verbose:
            print(f"  trial {t}: {'perp ' if sc.perp else 'parallel'} bay, "
                  f"{n_obs:3d} obs over {travelled:4.1f} m | "
                  f"ended ({pose[0]:+.2f}, {pose[1]:5.2f}) want "
                  f"({want[0]:+.2f}, {want[1]:5.2f}) | error {err:.2f} m "
                  f"{'OK' if good else 'OFF'}")
    if verbose:
        print(f"\n  {ok}/{trials} parked within 0.75 m of the bay"
              f"   median error {np.median(rows):.2f} m")
    return ok, trials


# ===================================================================== #
#  REAL FOOTAGE                                                         #
# ===================================================================== #
def annotate(src, dst, max_frames=None):
    """Run the driving model over any video and draw what it sees.

    This is the honest way to show the model on GTA V or BeamNG footage:
    it cannot steer a recording, so what it shows is the lane estimate and
    the steering the controller WOULD command, frame by frame."""
    from .drivenet import Driver
    drv = Driver()
    veh = Vehicle()
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    wr = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    t0 = time.time()
    sm_e = sm_p = 0.0
    while True:
        okf, frame = cap.read()
        if not okf or (max_frames and n >= max_frames):
            break
        r = drv(frame)
        # a little smoothing: perception noise should not reach the wheel
        sm_e = 0.72 * sm_e + 0.28 * r["e"]
        sm_p = 0.72 * sm_p + 0.28 * r["psi"]
        steer = stanley(sm_e, sm_p, 10.0, max_steer=veh.max_steer)
        vt = target_speed(r["kappa"], r["free"], v_max=14.0)
        sc = min(w, h) / 480.0
        cv2.rectangle(frame, (0, 0), (int(420 * sc), int(104 * sc)),
                      (16, 16, 18), -1)
        put = lambda s, x, y, c: cv2.putText(
            frame, s, (int(x * sc), int(y * sc)), cv2.FONT_HERSHEY_SIMPLEX,
            0.52 * sc, c, max(1, int(sc)), cv2.LINE_AA)
        conf = r["lane_conf"]
        col = (200, 200, 200) if conf > 0.5 else (110, 110, 130)
        put(f"lane offset  {sm_e:+.2f} m", 12, 26, col)
        put(f"heading      {math.degrees(sm_p):+.1f} deg", 12, 48, col)
        put(f"steer cmd    {math.degrees(steer):+.1f} deg", 12, 70,
            (120, 200, 255))
        put(f"suggest      {vt*3.6:.0f} km/h   lane {conf*100:.0f}%",
            12, 92, (120, 200, 255))
        if r["slot_conf"] > 0.6:
            put(f"BAY {r['slot_x']:+.1f} m across, {r['slot_y']:.1f} m ahead",
                12, 114, (120, 255, 180))
        wr.write(frame)
        n += 1
    cap.release(); wr.release()
    print(f"{n} frames -> {dst}  ({n/max(time.time()-t0,1e-6):.1f} fps)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "loop"
    if cmd == "loop":
        print("CLOSED-LOOP LANE KEEPING  (the model steers itself)\n")
        closed_loop(seeds=(0, 1, 2, 3, 4, 5),
                    save=os.path.join(OUT, "autodrive_loop.mp4"))
        print("\nsame track, game-style rendering:\n")
        closed_loop(seeds=(0, 1, 2), game=True)
    elif cmd == "park":
        print("CLOSED-LOOP PARKING\n")
        park_loop(8)
    elif cmd == "video":
        annotate(sys.argv[2], sys.argv[3],
                 int(sys.argv[4]) if len(sys.argv) > 4 else None)
