"""
drivedata - driving and parking scenes with EXACT geometry labels.

The paper in this project's sources trained Inception V3 on 100 GB of GTA V
frames to predict steering directly, got 35% accuracy, and had to amplify
the network's output by hand because it would not turn sharply enough.
That is not a failure of effort; it is the known failure of the method.
Behaviour cloning treats each frame as independent, so at deployment the
policy's own small errors move it into states the demonstrator never
visited, and the errors compound. Mapping pixels straight to a steering
number has no mechanism that pulls the car back to the middle of the lane.

So this generates labels for GEOMETRY, not for controls:

    e      cross-track error  - how far the car is from the lane centre
    psi    heading error      - how far its nose is off the lane direction
    kappa  curvature ahead    - how sharply the road bends in front
    free   free space ahead   - distance to the nearest obstacle

A controller turns those four numbers into steering and throttle, and the
controller is a closed-loop feedback law with known behaviour rather than
a learned mapping. A small perception error then produces a small steering
correction instead of a drift that feeds itself.

The second thing this does is the reason it should actually hold the road:
the camera is deliberately placed OFF the lane centre and MIS-ALIGNED with
it, across the full range the controller might ever reach. A human
demonstrator almost never drives at 1.2 m of offset and 15 degrees of
heading error, so a cloned policy has never seen the states it most needs
to recover from. Here those states are generated on purpose, uniformly.
That is the same idea as ChauffeurNet's random ego-pose augmentation, and
it is free when you own the renderer.

    python -m nv.drivedata preview      a sheet of labelled scenes
    python -m nv.drivedata build [n]
"""
import os
import sys

import cv2
import numpy as np

from . import scenegen as SX
from .drivegen import Camera, Path, to_cam, world_at, draw_quad

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "data")

IN_W, IN_H = 160, 80          # what the network sees
LANE_W = 3.5
ROAD_W = 7.2
MAX_E = 2.6                   # metres of offset covered
MAX_PSI = np.deg2rad(22)      # radians of heading error covered
SLOT_W, SLOT_L = 2.5, 5.0     # a parking bay
Y_NEAR, Y_FAR = 2.0, 20.0     # range band the bay head is encoded over


def enc_y(y):
    """Encode a bay's range as INVERSE depth in [-1, 1].

    Encoded linearly in metres, the network regressed toward the middle of
    the range: measured bias was +2.5 m at 0-3 m and -2.2 m at 12-15 m.
    That hedge is fatal here, because a car standing at the bay is told
    the bay is still 2.5 m ahead, so it creeps forward forever and never
    commits. Monocular range is read from how tall something is in the
    image, which goes as 1/distance, so inverse depth is both the natural
    parameterisation and the one that spends most of the output range on
    close bays - which is where the decision gets made."""
    y = np.clip(np.asarray(y, np.float64), Y_NEAR, Y_FAR)
    a, b = 1.0 / Y_FAR, 1.0 / Y_NEAR
    return np.clip(2.0 * (1.0 / y - a) / (b - a) - 1.0, -1.0, 1.0)


def dec_y(q):
    a, b = 1.0 / Y_FAR, 1.0 / Y_NEAR
    inv = (np.clip(np.asarray(q, np.float64), -1.0, 1.0) + 1.0) / 2.0 \
        * (b - a) + a
    return 1.0 / np.maximum(inv, 1e-6)


# ===================================================================== #
#  ROAD SCENE                                                           #
# ===================================================================== #
def _road_path(rng):
    """A stretch of road with one dominant curvature."""
    p = Path()
    kind = rng.random()
    if kind < 0.34:
        p.straight(120)
        kappa = 0.0
    elif kind < 0.78:
        R = float(rng.uniform(18, 160))
        sgn = 1 if rng.random() < 0.5 else -1
        p.straight(float(rng.uniform(5, 30))).turn(sgn * 90, R).straight(60)
        kappa = sgn / R
    else:                                   # tight junction turn
        R = float(rng.uniform(9, 20))
        sgn = 1 if rng.random() < 0.5 else -1
        p.straight(float(rng.uniform(3, 14))).turn(sgn * 90, R).straight(40)
        kappa = sgn / R
    return p, kappa


def _sky_ground(frame, cam, rng, night=False):
    h, w = frame.shape[:2]
    hv = int(np.clip(cam.cy, 1, h - 1))
    top = np.array([int(rng.integers(120, 200)), int(rng.integers(105, 185)),
                    int(rng.integers(85, 170))], np.float32)
    bot = np.array([int(rng.integers(185, 245))] * 3, np.float32)
    g = np.linspace(0, 1, hv, dtype=np.float32)[:, None, None]
    frame[:hv] = (top * (1 - g) + bot * g).astype(np.uint8)
    frame[hv:] = (int(rng.integers(70, 110)), int(rng.integers(75, 115)),
                  int(rng.integers(65, 105)))


# Segmentation class ids. The renderer knows exactly which pixels it
# painted as tarmac and which as paint, so the mask is not an annotation
# that might be wrong - it is the same polygon list the colour pass used.
SEG_BG, SEG_ROAD, SEG_MARK = 0, 1, 2
SEG_NAMES = {SEG_BG: "background", SEG_ROAD: "drivable", SEG_MARK: "marking"}


def _draw_road(frame, cam, pts, hdg, s, d0, cam_xz, cam_th, cam_h, rng,
               markings=True, mask=None):
    far = 90.0
    steps = np.arange(d0 + 1.2, d0 + far, 2.2)
    road_c = (int(rng.integers(44, 78)),) * 3
    quads = []
    for a, b in zip(steps, steps[1:]):
        P = to_cam(np.stack([world_at(pts, hdg, s, b, -ROAD_W / 2),
                             world_at(pts, hdg, s, b, ROAD_W / 2),
                             world_at(pts, hdg, s, a, ROAD_W / 2),
                             world_at(pts, hdg, s, a, -ROAD_W / 2)]),
                   cam_xz, cam_th, cam_h)
        if np.any(P[:, 2] < 0.5):
            continue
        uv, _ = cam.project(P)
        quads.append((b, uv.astype(np.int32)))
    for _, q in sorted(quads, key=lambda x: -x[0]):
        cv2.fillConvexPoly(frame, q, road_c, cv2.LINE_AA)
        if mask is not None:
            cv2.fillConvexPoly(mask, q, SEG_ROAD)
    if not markings:
        return
    col = (int(rng.integers(205, 245)),) * 3
    for off, dash in ((0.0, True), (-ROAD_W / 2 + 0.28, False),
                      (ROAD_W / 2 - 0.28, False)):
        a = d0 + 1.2
        while a < d0 + far:
            L = 3.0 if dash else 2.4
            if dash and (int(a / 6.0) % 2 == 1):
                a += L
                continue
            P = to_cam(np.stack([world_at(pts, hdg, s, a, off - 0.085),
                                 world_at(pts, hdg, s, a, off + 0.085),
                                 world_at(pts, hdg, s, a + L, off + 0.085),
                                 world_at(pts, hdg, s, a + L, off - 0.085)]),
                       cam_xz, cam_th, cam_h)
            if np.all(P[:, 2] > 0.6):
                uv, _ = cam.project(P)
                cv2.fillConvexPoly(frame, uv.astype(np.int32), col, cv2.LINE_AA)
                if mask is not None:
                    cv2.fillConvexPoly(mask, uv.astype(np.int32), SEG_MARK)
            a += L + (3.0 if dash else 0.0)


def _roadside(frame, cam, pts, hdg, s, d0, cam_xz, cam_th, cam_h, rng, n=16):
    items = []
    for _ in range(n):
        d = d0 + float(rng.uniform(4, 85))
        lat = (1 if rng.random() < 0.5 else -1) * float(rng.uniform(5.0, 13.0))
        hh = float(rng.uniform(1.6, 5.5)); ww = float(rng.uniform(1.0, 3.2))
        img = np.zeros((64, 48, 4), np.uint8)
        c = (int(rng.integers(18, 95)), int(rng.integers(55, 150)),
             int(rng.integers(15, 90)), 255)
        if rng.random() < 0.65:
            cv2.ellipse(img, (24, 24), (22, 22), 0, 0, 360, c, -1)
            cv2.rectangle(img, (20, 40), (28, 64), (40, 52, 72, 255), -1)
        else:
            cv2.rectangle(img, (2, 2), (46, 62),
                          (int(rng.integers(60, 200)),) * 3 + (255,), -1)
        base = world_at(pts, hdg, s, d, lat, 0.0)
        top = world_at(pts, hdg, s, d, lat, hh)
        th = hdg[int(np.clip(np.searchsorted(s, d), 0, len(s) - 1))]
        nx, nz = np.cos(th), -np.sin(th)
        half = ww / 2
        P = to_cam(np.stack([
            [top[0] - nx * half, top[1], top[2] - nz * half],
            [top[0] + nx * half, top[1], top[2] + nz * half],
            [base[0] + nx * half, base[1], base[2] + nz * half],
            [base[0] - nx * half, base[1], base[2] - nz * half]]),
            cam_xz, cam_th, cam_h)
        items.append((float(P[:, 2].mean()), P, img))
    for _, P, img in sorted(items, key=lambda x: -x[0]):
        draw_quad(frame, cam, P, img)


def _lead_vehicle(frame, cam, pts, hdg, s, d0, cam_xz, cam_th, cam_h, rng):
    """A car ahead in the lane. Returns its distance, or None."""
    if rng.random() > 0.42:
        return None
    dist = float(rng.uniform(5.0, 55.0))
    lat = float(rng.uniform(-0.9, 0.9))
    w, h = 1.85, 1.5
    img = np.zeros((60, 74, 4), np.uint8)
    body = (int(rng.integers(25, 215)), int(rng.integers(25, 215)),
            int(rng.integers(25, 215)), 255)
    cv2.rectangle(img, (4, 16), (70, 52), body, -1)
    cv2.rectangle(img, (12, 4), (62, 20), (40, 45, 50, 255), -1)
    for x in (12, 56):
        cv2.rectangle(img, (x, 34), (x + 8, 44), (30, 30, 210, 255), -1)
    base = world_at(pts, hdg, s, d0 + dist, lat, 0.0)
    top = world_at(pts, hdg, s, d0 + dist, lat, h)
    th = hdg[int(np.clip(np.searchsorted(s, d0 + dist), 0, len(s) - 1))]
    nx, nz = np.cos(th), -np.sin(th)
    P = to_cam(np.stack([
        [top[0] - nx * w / 2, top[1], top[2] - nz * w / 2],
        [top[0] + nx * w / 2, top[1], top[2] + nz * w / 2],
        [base[0] + nx * w / 2, base[1], base[2] + nz * w / 2],
        [base[0] - nx * w / 2, base[1], base[2] - nz * w / 2]]),
        cam_xz, cam_th, cam_h)
    if P[:, 2].min() < 0.9:
        return None
    draw_quad(frame, cam, P, img)
    return dist


def make_road(rng, w=IN_W * 2, h=IN_H * 2, game=None):
    """-> (image, labels). Labels are exact: they come from the geometry
    the scene was drawn from, not from a human's steering."""
    game = (rng.random() < 0.30) if game is None else game
    cam = Camera(w, h, hfov=float(rng.uniform(70, 105)),
                 cam_h=float(rng.uniform(1.05, 1.55)))
    p, kappa = _road_path(rng)
    pts, hdg, s = p.build()
    total = s[-1]
    d0 = float(rng.uniform(2.0, max(3.0, total - 75)))
    i = int(np.clip(np.searchsorted(s, d0), 0, len(s) - 1))
    lane_th = hdg[i]

    # the ego pose is deliberately wrong, by design and uniformly
    e = float(rng.uniform(-MAX_E, MAX_E))
    psi = float(rng.uniform(-MAX_PSI, MAX_PSI))
    cx, cz = pts[i]
    nx, nz = np.cos(lane_th), -np.sin(lane_th)
    cam_xz = (cx + nx * e, cz + nz * e)
    cam_th = lane_th + psi

    # curvature measured where it matters: ~12 m ahead, not underneath
    look = min(total - 1.0, d0 + 12.0)
    j = int(np.clip(np.searchsorted(s, look), 0, len(s) - 1))
    dth = float(((hdg[j] - hdg[i] + np.pi) % (2 * np.pi)) - np.pi)
    ds = max(1e-3, float(s[j] - s[i]))
    kappa_ahead = dth / ds

    frame = np.zeros((h, w, 3), np.uint8)
    _sky_ground(frame, cam, rng)
    _draw_road(frame, cam, pts, hdg, s, d0, cam_xz, cam_th, cam.cam_h, rng,
               markings=rng.random() < 0.88)
    _roadside(frame, cam, pts, hdg, s, d0, cam_xz, cam_th, cam.cam_h, rng)
    lead = _lead_vehicle(frame, cam, pts, hdg, s, d0, cam_xz, cam_th,
                         cam.cam_h, rng)

    frame = _degrade(frame, rng, game)
    img = cv2.resize(frame, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    free = 1.0 if lead is None else float(np.clip(lead / 60.0, 0, 1))
    return img, {"e": e / MAX_E, "psi": psi / MAX_PSI,
                 "kappa": float(np.clip(kappa_ahead / 0.12, -1, 1)),
                 "free": free, "valid": 1.0, "slot": 0.0,
                 "slot_x": 0.0, "slot_y": 0.0, "slot_a": 0.0}


# ===================================================================== #
#  PARKING SCENE                                                        #
# ===================================================================== #
def make_park(rng, w=IN_W * 2, h=IN_H * 2, game=None):
    """A bay to the side, painted on tarmac, sometimes occupied.

    The network is asked where the bay's ENTRANCE is and how it is
    oriented, in metres relative to the car - not how to steer into it.
    Steering into it is a path-planning problem with an exact answer
    (Reeds-Shepp), and a planner that knows the car's turning circle will
    beat anything a network guesses."""
    game = (rng.random() < 0.30) if game is None else game
    cam = Camera(w, h, hfov=float(rng.uniform(85, 120)),
                 cam_h=float(rng.uniform(1.0, 1.5)))
    pts = np.array([[0.0, zz] for zz in np.arange(0, 140, 0.25)])
    hdg = np.zeros(len(pts)); s = np.arange(len(pts)) * 0.25
    d0 = 2.0
    e = float(rng.uniform(-1.4, 1.4)); psi = float(rng.uniform(-0.35, 0.35))
    cam_xz = (e, d0); cam_th = psi

    frame = np.zeros((h, w, 3), np.uint8)
    _sky_ground(frame, cam, rng)
    # A car park is a wide apron, not a 7 m road. Drawn narrow, the bays
    # fell outside the tarmac and off the side of the frame, and a forward
    # camera at 1.2 m saw them as slivers near the horizon - the scenes were
    # unlearnable. Real parking systems use four fisheye cameras and a
    # bird's-eye stitch for exactly this reason; with one forward camera the
    # honest geometry is driving DOWN an aisle with bays either side.
    _draw_apron(frame, cam, cam_xz, cam_th, cam.cam_h, rng)

    side = 1 if rng.random() < 0.5 else -1
    ahead = float(rng.uniform(3.5, 15.0))
    lat = side * float(rng.uniform(2.9, 4.2))
    perpendicular = rng.random() < 0.62
    ang = (np.pi / 2 if perpendicular else 0.0) * side
    nbay = int(rng.integers(2, 6))
    target = int(rng.integers(0, nbay))
    occupied = [rng.random() < 0.42 for _ in range(nbay)]
    occupied[target] = False
    paint = (int(rng.integers(205, 248)),) * 3
    quads = []
    for k in range(nbay):
        along = ahead + (k - target) * (SLOT_W + 0.15)
        if perpendicular:
            corners = [(lat - side * SLOT_L / 2, along - SLOT_W / 2),
                       (lat + side * SLOT_L / 2, along - SLOT_W / 2),
                       (lat + side * SLOT_L / 2, along + SLOT_W / 2),
                       (lat - side * SLOT_L / 2, along + SLOT_W / 2)]
        else:
            corners = [(lat - side * SLOT_W / 2, along - SLOT_L / 2),
                       (lat + side * SLOT_W / 2, along - SLOT_L / 2),
                       (lat + side * SLOT_W / 2, along + SLOT_L / 2),
                       (lat - side * SLOT_W / 2, along + SLOT_L / 2)]
        W3 = np.stack([[xx, 0.0, zz] for xx, zz in corners])
        P = to_cam(W3, cam_xz, cam_th, cam.cam_h)
        if P[:, 2].min() < 0.6:
            continue
        uv, _ = cam.project(P)
        quads.append((float(P[:, 2].mean()), uv.astype(np.int32),
                      k, occupied[k]))
    for _, uv, k, occ in sorted(quads, key=lambda x: -x[0]):
        if occ:
            cv2.fillConvexPoly(frame, uv,
                               (int(rng.integers(25, 200)),
                                int(rng.integers(25, 200)),
                                int(rng.integers(25, 200))), cv2.LINE_AA)
        cv2.polylines(frame, [uv], True, paint,
                      max(2, int(0.007 * w)), cv2.LINE_AA)
    # the target bay's entrance centre, in the CAR's frame, in metres
    along = ahead
    ex = lat - side * (SLOT_L / 2 if perpendicular else 0.0)
    ez = along
    dx, dz = ex - cam_xz[0], ez - cam_xz[1]
    c, sn = np.cos(-cam_th), np.sin(-cam_th)
    rx = dx * c + dz * sn
    rz = -dx * sn + dz * c
    frame = _degrade(frame, rng, game)
    img = cv2.resize(frame, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    return img, {"e": e / MAX_E, "psi": psi / MAX_PSI, "kappa": 0.0,
                 "free": 1.0, "valid": 0.0, "slot": 1.0,
                 "slot_x": float(np.clip(rx / 8.0, -1, 1)),
                 "slot_y": float(enc_y(rz)),
                 "slot_a": float(np.clip((ang - cam_th) / (np.pi / 2), -1, 1))}


def _draw_apron(frame, cam, cam_xz, cam_th, cam_h, rng, half=16.0, far=60.0):
    """Flat tarmac, wide enough that bays on both sides are on the ground."""
    col = (int(rng.integers(52, 92)),) * 3
    steps = np.arange(1.0, far, 2.5)
    quads = []
    for a, b in zip(steps, steps[1:]):
        W3 = np.stack([[-half, 0.0, b], [half, 0.0, b],
                       [half, 0.0, a], [-half, 0.0, a]])
        P = to_cam(W3, cam_xz, cam_th, cam_h)
        if np.any(P[:, 2] < 0.5):
            continue
        uv, _ = cam.project(P)
        quads.append((b, uv.astype(np.int32)))
    for _, q in sorted(quads, key=lambda x: -x[0]):
        cv2.fillConvexPoly(frame, q, col, cv2.LINE_AA)


SEG_W, SEG_H = 160, 96


def make_seg(rng, w=SEG_W * 2, h=SEG_H * 2, game=None):
    """A road scene plus its exact drivable-area and lane-marking mask.

    Roadside objects and the lead vehicle are drawn AFTER the mask is
    taken and then punched out of it, so a car standing on the road does
    not stay labelled drivable - which is the one place a naive synthetic
    mask would teach the model something false."""
    game = (rng.random() < 0.30) if game is None else game
    cam = Camera(w, h, hfov=float(rng.uniform(70, 110)),
                 cam_h=float(rng.uniform(1.05, 1.60)))
    p, _ = _road_path(rng)
    pts, hdg, s = p.build()
    total = s[-1]
    d0 = float(rng.uniform(2.0, max(3.0, total - 75)))
    i = int(np.clip(np.searchsorted(s, d0), 0, len(s) - 1))
    lane_th = hdg[i]
    e = float(rng.uniform(-MAX_E, MAX_E))
    psi = float(rng.uniform(-MAX_PSI, MAX_PSI))
    cx, cz = pts[i]
    nx, nz = np.cos(lane_th), -np.sin(lane_th)
    cam_xz = (cx + nx * e, cz + nz * e)
    cam_th = lane_th + psi

    frame = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    _sky_ground(frame, cam, rng)
    _draw_road(frame, cam, pts, hdg, s, d0, cam_xz, cam_th, cam.cam_h, rng,
               markings=rng.random() < 0.88, mask=mask)
    occl = np.zeros((h, w), np.uint8)
    before = frame.copy()
    _roadside(frame, cam, pts, hdg, s, d0, cam_xz, cam_th, cam.cam_h, rng)
    _lead_vehicle(frame, cam, pts, hdg, s, d0, cam_xz, cam_th, cam.cam_h, rng)
    # anything the later passes painted over is no longer drivable
    occl = (np.abs(frame.astype(np.int16)
                   - before.astype(np.int16)).sum(2) > 24).astype(np.uint8)
    mask[occl > 0] = SEG_BG

    frame = _degrade(frame, rng, game)
    img = cv2.resize(frame, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, (SEG_W, SEG_H), interpolation=cv2.INTER_NEAREST)
    return img, m


class ParkScene:
    """A fixed car park that can be re-rendered from ANY pose.

    make_park() draws one frame from one pose, which is all training
    needs. Driving into a bay needs the view to update as the car moves,
    so the layout is held still here and only the camera moves. The
    drawing is the same code, so the pixels stay in the training
    distribution."""

    def __init__(self, rng, side=None, perpendicular=None, nbay=None):
        self.rng = rng
        self.side = (1 if rng.random() < 0.5 else -1) if side is None else side
        self.perp = (rng.random() < 0.62) if perpendicular is None \
            else perpendicular
        self.ahead = float(rng.uniform(5.0, 14.0))
        self.lat = self.side * float(rng.uniform(3.0, 4.2))
        self.n = int(rng.integers(2, 6)) if nbay is None else nbay
        self.target = int(rng.integers(0, self.n))
        self.occ = [rng.random() < 0.42 for _ in range(self.n)]
        self.occ[self.target] = False
        self.hfov = float(rng.uniform(88, 112))
        self.cam_h = float(rng.uniform(1.05, 1.45))
        self.paint = (int(rng.integers(205, 248)),) * 3
        self.fill = [(int(rng.integers(25, 200)), int(rng.integers(25, 200)),
                      int(rng.integers(25, 200))) for _ in range(self.n)]
        self.game = rng.random() < 0.30
        self.seed = int(rng.integers(0, 2**31 - 1))

    def entrance(self):
        """The target bay's entrance centre, in WORLD coords (x, z)."""
        if self.perp:
            return (self.lat - self.side * SLOT_L / 2, self.ahead)
        return (self.lat, self.ahead)

    def bay_angle(self):
        return (np.pi / 2 if self.perp else 0.0) * self.side

    def view(self, pose, w=IN_W * 2, h=IN_H * 2):
        x, z, th = pose
        rng = np.random.default_rng(int(abs(x * 977 + z * 131) % 99991))
        cam = Camera(w, h, hfov=self.hfov, cam_h=self.cam_h)
        frame = np.zeros((h, w, 3), np.uint8)
        # a FIXED rng for the fixed parts of the world, so the sky and the
        # tarmac do not flicker between frames of one approach
        fixed = np.random.default_rng(self.seed)
        _sky_ground(frame, cam, fixed)
        _draw_apron(frame, cam, (x, z), th, cam.cam_h, fixed)
        quads = []
        for k in range(self.n):
            along = self.ahead + (k - self.target) * (SLOT_W + 0.15)
            s2, l2 = self.side, self.lat
            if self.perp:
                corners = [(l2 - s2 * SLOT_L / 2, along - SLOT_W / 2),
                           (l2 + s2 * SLOT_L / 2, along - SLOT_W / 2),
                           (l2 + s2 * SLOT_L / 2, along + SLOT_W / 2),
                           (l2 - s2 * SLOT_L / 2, along + SLOT_W / 2)]
            else:
                corners = [(l2 - s2 * SLOT_W / 2, along - SLOT_L / 2),
                           (l2 + s2 * SLOT_W / 2, along - SLOT_L / 2),
                           (l2 + s2 * SLOT_W / 2, along + SLOT_L / 2),
                           (l2 - s2 * SLOT_W / 2, along + SLOT_L / 2)]
            W3 = np.stack([[xx, 0.0, zz] for xx, zz in corners])
            P = to_cam(W3, (x, z), th, cam.cam_h)
            if P[:, 2].min() < 0.6:
                continue
            uv, _ = cam.project(P)
            quads.append((float(P[:, 2].mean()), uv.astype(np.int32), k))
        for _, uv, k in sorted(quads, key=lambda q: -q[0]):
            if self.occ[k]:
                cv2.fillConvexPoly(frame, uv, self.fill[k], cv2.LINE_AA)
            cv2.polylines(frame, [uv], True, self.paint,
                          max(2, int(0.007 * w)), cv2.LINE_AA)
        # EVERY training sample went through _degrade - game rendering, or
        # lighting plus sensor noise. Rendering the closed-loop frames
        # clean put them outside the distribution the network was fitted
        # to, and its range estimate drifted 4 m at the very moment the
        # car needed it most. A fixed rng keeps the degradation steady
        # across the frames of one approach instead of flickering.
        return _degrade(frame, np.random.default_rng(self.seed), self.game)


def _degrade(frame, rng, game):
    if game:
        frame = SX.game_render(frame, rng)
    else:
        frame = SX.light_and_weather(frame, rng)
        frame = SX.sensor(frame, rng)
    if rng.random() < 0.4:
        frame = SX.motion_blur(frame, int(rng.integers(2, 9)),
                               float(rng.integers(0, 20)))
    return frame


KEYS = ["e", "psi", "kappa", "free", "valid", "slot", "slot_x", "slot_y",
        "slot_a"]


def _one(args):
    seed, kind = args
    rng = np.random.default_rng(seed)
    img, lab = (make_park(rng) if kind == "park" else make_road(rng))
    return img, np.array([lab[k] for k in KEYS], np.float32)


def build(n=50000, seed0=0, tag="drive", park_frac=0.34, workers=None):
    from multiprocessing import Pool
    jobs = [(seed0 + i, "park" if (i % 100) < int(park_frac * 100) else "road")
            for i in range(n)]
    X = np.zeros((n, IN_H, IN_W, 3), np.uint8)
    Y = np.zeros((n, len(KEYS)), np.float32)
    workers = workers or max(1, os.cpu_count() or 2)
    with Pool(workers) as pool:
        for i, (im, y) in enumerate(pool.imap(_one, jobs, chunksize=128)):
            X[i] = im; Y[i] = y
            if (i + 1) % 10000 == 0:
                print(f"  {tag}: {i+1}/{n}", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, f"{tag}.npz"), X=X, Y=Y,
             keys=np.array(KEYS))
    print(f"{tag}: {n} scenes ({int((Y[:, 5] > 0.5).sum())} parking) "
          f"-> data/{tag}.npz ({X.nbytes/1e6:.0f} MB)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "preview"
    if cmd == "build":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 50000
        build(n, seed0=1_000, tag="drive")
        build(max(2000, n // 10), seed0=9_000_000, tag="driveval")
    else:
        rng = np.random.default_rng(0)
        tiles = []
        for i in range(24):
            im, lab = (make_park(rng) if i % 3 == 2 else make_road(rng))
            t = cv2.resize(im, (IN_W * 2, IN_H * 2),
                           interpolation=cv2.INTER_NEAREST)
            t = cv2.copyMakeBorder(t, 0, 30, 0, 0, cv2.BORDER_CONSTANT,
                                   value=(18, 18, 18))
            if lab["slot"] > 0.5:
                txt = f"PARK x{lab['slot_x']:+.2f} y{lab['slot_y']:.2f}"
            else:
                txt = f"e{lab['e']:+.2f} psi{lab['psi']:+.2f}"
            cv2.putText(t, txt, (2, IN_H * 2 + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (210, 210, 210), 1,
                        cv2.LINE_AA)
            cv2.putText(t, f"k{lab['kappa']:+.2f} free{lab['free']:.2f}",
                        (2, IN_H * 2 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                        (130, 190, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        rows = [np.hstack(tiles[i:i + 6]) for i in range(0, 24, 6)]
        cv2.imwrite("out/drive_scenes.png", np.vstack(rows))
        print("out/drive_scenes.png")
