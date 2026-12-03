"""
control - the part that is NOT a neural network, on purpose.

The network says where the car is relative to the lane, or where the bay
is. This file decides what to do about it, and it decides with geometry
and feedback laws rather than a learned mapping. That split is the whole
reason this should hold a road instead of wandering off one.

Why not let the network output steering directly. Behaviour cloning trains
on frames the demonstrator visited, treating each as independent. At
deployment the policy's own small errors move it into states the
demonstrator never visited, where it has nothing good to imitate, so the
next action is worse - errors compound. The source paper in this project
hit exactly that: 100 GB of GTA V frames, Inception V3, 35% steering
accuracy, and a model whose output they had to multiply by hand because it
would not turn far enough.

A feedback law has no such failure. Stanley's steering is

    delta = psi + atan(k * e / (v + ks))

- the heading term aligns the car with the lane, the cross-track term pulls
it back to the centre, and the v in the denominator softens the correction
as speed rises so it does not oscillate. If perception is 10 cm out, the
steering is slightly out; it does not run away. There is no state from
which this law does not point back at the lane.

Parking is planned, not steered by feel. Both manoeuvres here are exact
under the kinematic bicycle model: a car with wheelbase L at steering
angle delta turns on a circle of radius L/tan(delta), so a bay at a known
pose implies known arcs. simulate() integrates the same model to show
where the car ends up, so the claim is checkable rather than asserted.
"""
import math

import numpy as np

# ------------------------------------------------------------- vehicle
class Vehicle:
    """Kinematic bicycle. Defaults are a mid-size saloon; GTA V's sedans
    are close enough that the arcs look right in game."""

    def __init__(self, wheelbase=2.75, width=1.85, length=4.7,
                 max_steer_deg=35.0, front_overhang=0.9):
        self.L = float(wheelbase)
        self.W = float(width)
        self.len = float(length)
        self.max_steer = math.radians(max_steer_deg)
        self.front = float(front_overhang)

    @property
    def min_radius(self):
        return self.L / math.tan(self.max_steer)

    def step(self, pose, v, steer, dt):
        """pose = (x, y, theta). Returns the next pose."""
        x, y, th = pose
        steer = float(np.clip(steer, -self.max_steer, self.max_steer))
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += v / self.L * math.tan(steer) * dt
        return (x, y, (th + math.pi) % (2 * math.pi) - math.pi)


# ------------------------------------------------------- lateral control
def stanley(cross_track, heading_err, speed, k=2.2, ks=1.2, max_steer=None):
    """The lane-keeping law. `cross_track` is metres right-of-centre
    (positive means the car is right of where it should be), `heading_err`
    is radians."""
    # Sign convention, fixed by simulation rather than by argument: the
    # path runs along +y, heading_err = path_heading - vehicle_heading, and
    # cross_track is positive when the car is RIGHT of the path. Positive
    # steering increases heading, which turns left - so a car that is right
    # of the path needs a POSITIVE cross-track term. The first version had
    # this negated and the car drove 144 m off the road in simulation.
    delta = heading_err + math.atan2(k * cross_track, abs(speed) + ks)
    if max_steer is not None:
        delta = float(np.clip(delta, -max_steer, max_steer))
    return delta


def pure_pursuit(dx, dy, wheelbase, lookahead):
    """Steering that puts the car on an arc through a point `lookahead`
    ahead. Used on the reversing arcs, where Stanley's front-axle
    formulation is the wrong way round."""
    if lookahead < 1e-3:
        return 0.0
    alpha = math.atan2(dy, dx)
    return math.atan2(2.0 * wheelbase * math.sin(alpha), lookahead)


# --------------------------------------------------- longitudinal control
def target_speed(curvature, free_ahead_m, v_max=14.0, a_lat=2.6,
                 a_brake=3.2, d_safe=6.0):
    """Speed the car should be doing.

    Two limits, both physical: how fast this bend can be taken without
    exceeding a comfortable lateral acceleration, and how fast you can be
    going and still stop inside the free space ahead."""
    v = v_max
    k = abs(float(curvature))
    if k > 1e-4:
        v = min(v, math.sqrt(a_lat / k))
    d = max(0.0, float(free_ahead_m) - d_safe)
    v = min(v, math.sqrt(max(0.0, 2.0 * a_brake * d)))
    return float(max(0.0, v))


def throttle_brake(v_now, v_target, kp=0.45):
    """-> (throttle 0..1, brake 0..1). One of them is always zero."""
    err = v_target - v_now
    if err >= 0:
        return float(np.clip(kp * err, 0, 1)), 0.0
    return 0.0, float(np.clip(-kp * err * 1.4, 0, 1))


# ===================================================================== #
#  PARKING                                                              #
# ===================================================================== #
class Segment:
    """One arc or straight: a gear, a steering angle, and a distance."""

    def __init__(self, gear, steer, dist, label=""):
        self.gear = int(gear)          # +1 forward, -1 reverse
        self.steer = float(steer)
        self.dist = float(dist)
        self.label = label

    def __repr__(self):
        return (f"<{self.label} {'fwd' if self.gear > 0 else 'rev'} "
                f"steer {math.degrees(self.steer):+.0f} deg "
                f"{self.dist:.2f} m>")


def _roll(pose, veh, gear, steer, dist, speed=1.0, dt=0.01):
    """Integrate one segment of the kinematic model."""
    n = max(1, int(dist / max(speed * dt, 1e-9)))
    for _ in range(n):
        pose = veh.step(pose, gear * speed, steer, dt)
    return pose


def _plan_backwards(goal, veh, segs_rev):
    """Work the manoeuvre out from the GOAL, not from the start.

    Every segment is run in reverse from where the car must finish, which
    gives the staging pose it has to reach first. The kinematic model is
    reversible - undoing a reverse arc is driving the same arc forwards -
    so this is exact, and it removes the hand-derived trigonometry that got
    two signs wrong and parked the car 10 m from the bay on the wrong side.
    """
    pose = goal
    for gear, steer, dist in reversed(segs_rev):
        pose = _roll(pose, veh, -gear, steer, dist)
    return pose


def plan_perpendicular(slot_x, slot_y, slot_theta, veh, side=None):
    """Reverse into a bay at right angles to the aisle.

    The car ends with its rear in the bay and its nose pointing back out at
    the aisle - which is how anyone parks, and is why the final heading is
    not the bay's own direction.

    (slot_x, slot_y) is the bay entrance in the car's frame: x right, y
    forward, metres. The car starts at the origin facing +y."""
    R = veh.min_radius * 1.25
    side = (1 if slot_x >= 0 else -1) if side is None else side
    depth = 2.6
    # reversing into a bay on the right leaves the nose pointing left
    th_goal = math.pi if side > 0 else 0.0
    # rear axle sits `depth` inside the bay
    gx = slot_x + side * depth
    gy = slot_y
    # Reversing turns the heading the opposite way to the steering sign,
    # so a right-hand bay needs left lock. Determined by integration below.
    steer = -math.atan(veh.L / R) * side
    arc = 0.5 * math.pi * R
    plan = [(-1, steer, arc), (-1, 0.0, depth)]
    stage = _plan_backwards((gx, gy, th_goal), veh, plan)

    segs = []
    # close the lateral gap first if the staging point is off the aisle
    if abs(stage[0]) > 0.12:
        shift = stage[0]
        Rs = veh.min_radius * 2.4
        phi = math.acos(float(np.clip(1.0 - abs(shift) / (2.0 * Rs), -1, 1)))
        ss = math.atan(veh.L / Rs) * (1 if shift > 0 else -1)
        segs.append(Segment(+1, -ss, phi * Rs, "ease across"))
        segs.append(Segment(+1, ss, phi * Rs, "straighten"))
        probe = (0.0, 0.0, math.pi / 2)
        for sg in segs:
            probe = _roll(probe, veh, sg.gear, sg.steer, sg.dist)
        run = stage[1] - probe[1]
    else:
        run = stage[1]
    if run > 0.05:
        segs.append(Segment(+1, 0.0, run, "pull alongside"))
    segs.append(Segment(-1, steer, arc, "reverse swing"))
    segs.append(Segment(-1, 0.0, depth, "straighten in"))
    return segs


def plan_parallel(slot_x, slot_y, slot_theta, veh):
    """The classic two-arc reverse into a kerbside space.

    Full lock one way until the heading has swung by phi, then full lock
    the other way for the same swing, which returns the car to its original
    heading displaced sideways. phi falls out of the geometry:

        cos(phi) = 1 - offset / (2R)
    """
    R = veh.min_radius * 1.15
    side = 1 if slot_x >= 0 else -1
    offset = abs(slot_x)
    phi = math.acos(float(np.clip(1.0 - offset / (2.0 * R), -1.0, 1.0)))
    steer = math.atan(veh.L / R)
    arc = phi * R
    # Reversing inverts the steering-to-heading sign. The first version
    # had this the other way round and parked the car on the opposite side
    # of the road - a perfect mirror image, 5.2 m out, which is the
    # signature of a single flipped sign rather than bad geometry.
    plan = [(-1, -steer * side, arc), (-1, steer * side, arc)]
    goal = (slot_x, slot_y, math.pi / 2)
    stage = _plan_backwards(goal, veh, plan)
    segs = []
    run = stage[1]
    if run > 0.05:
        segs.append(Segment(+1, 0.0, run, "draw level"))
    segs.append(Segment(-1, -steer * side, arc, "swing in"))
    segs.append(Segment(-1, steer * side, arc, "swing straight"))
    return segs


def simulate(segs, veh, pose=(0.0, 0.0, math.pi / 2), dt=0.02, speed=1.1):
    """Integrate the plan through the same kinematic model, so the end pose
    is a prediction that can be checked rather than a claim."""
    track = [pose]
    for sg in segs:
        n = max(1, int(sg.dist / max(speed * dt, 1e-6)))
        for _ in range(n):
            pose = veh.step(pose, sg.gear * speed, sg.steer, dt)
            track.append(pose)
    return pose, np.array(track)


class ParkingManager:
    """Walks the plan, one segment at a time, from measured odometry.

    It is a state machine and not a policy: at any moment it knows which
    segment it is on and how far through it is, so it can be stopped,
    resumed or aborted, and it cannot invent a manoeuvre that was not
    planned."""

    def __init__(self, veh, speed=1.1):
        self.veh = veh
        self.speed = float(speed)
        self.segs = []
        self.i = 0
        self.done_dist = 0.0
        self.active = False

    def start(self, slot_x, slot_y, slot_theta, kind="perpendicular"):
        self.segs = (plan_parallel(slot_x, slot_y, slot_theta, self.veh)
                     if kind == "parallel" else
                     plan_perpendicular(slot_x, slot_y, slot_theta, self.veh))
        self.i = 0
        self.done_dist = 0.0
        self.active = True
        return self.segs

    def update(self, travelled):
        """travelled: metres since the last call (always positive).
        -> dict with gear, steer, speed, and whether it has finished."""
        if not self.active or self.i >= len(self.segs):
            self.active = False
            return {"gear": 0, "steer": 0.0, "speed": 0.0, "done": True,
                    "segment": None, "progress": 1.0}
        sg = self.segs[self.i]
        self.done_dist += abs(travelled)
        if self.done_dist >= sg.dist:
            self.i += 1
            self.done_dist = 0.0
            if self.i >= len(self.segs):
                self.active = False
                return {"gear": 0, "steer": 0.0, "speed": 0.0, "done": True,
                        "segment": None, "progress": 1.0}
            sg = self.segs[self.i]
        return {"gear": sg.gear, "steer": sg.steer, "speed": self.speed,
                "done": False, "segment": sg.label,
                "progress": round(self.i / max(1, len(self.segs)), 2)}


# ===================================================================== #
#  SELF TEST - geometry only, no model, no video                        #
# ===================================================================== #
def selftest():
    veh = Vehicle()
    print(f"vehicle: wheelbase {veh.L} m, max steer "
          f"{math.degrees(veh.max_steer):.0f} deg, "
          f"minimum turning radius {veh.min_radius:.2f} m\n")

    # -- a lane-keeping run must converge from a badly wrong start.
    # The lane runs along +y, so cross-track is x and the wanted heading
    # is pi/2. Getting this frame right in the TEST mattered as much as in
    # the controller: the first version measured cross-track along the
    # direction of travel and reported a diverging run as a settled one.
    print("  lane keeping, closed loop:")
    worst = 0.0
    for e0, psi0 in ((1.8, 0.25), (-2.2, -0.3), (2.4, -0.35), (-1.0, 0.4)):
        pose = (e0, 0.0, math.pi / 2 + psi0)
        v = 9.0
        for _ in range(1200):
            he = math.pi / 2 - pose[2]
            he = (he + math.pi) % (2 * math.pi) - math.pi
            d = stanley(pose[0], he, v, max_steer=veh.max_steer)
            pose = veh.step(pose, v, d, 0.02)
        he = abs(((math.pi / 2 - pose[2] + math.pi) % (2 * math.pi)) - math.pi)
        worst = max(worst, abs(pose[0]))
        print(f"    start {e0:+.1f} m off / {math.degrees(psi0):+.0f} deg "
              f"-> settles at {pose[0]:+.3f} m, "
              f"{math.degrees(he):.2f} deg heading error")
    print(f"    worst residual offset: {worst:.4f} m "
          f"{'(converged)' if worst < 0.05 else '(DID NOT CONVERGE)'}")

    # -- speed law
    print(f"\n  straight road, clear:        "
          f"{target_speed(0.0, 100):.1f} m/s")
    print(f"  40 m radius bend:            "
          f"{target_speed(1/40.0, 100):.1f} m/s")
    print(f"  12 m radius junction turn:   "
          f"{target_speed(1/12.0, 100):.1f} m/s")
    print(f"  clear bend but car 12 m ahead: "
          f"{target_speed(1/40.0, 12):.1f} m/s")
    print(f"  obstacle at 6 m:             "
          f"{target_speed(0.0, 6):.1f} m/s")

    # -- parking, checked by integrating the plan
    print()
    for kind, sx, sy in (("perpendicular", 3.1, 7.0),
                         ("perpendicular", -3.1, 9.0),
                         ("parallel", 2.6, 6.0)):
        segs = (plan_parallel(sx, sy, 0.0, veh) if kind == "parallel"
                else plan_perpendicular(sx, sy, 0.0, veh))
        end, track = simulate(segs, veh)
        # the car starts at the origin facing +y; the bay is at (sx, sy)
        if kind == "parallel":
            want = (sx, sy, math.pi / 2)
        else:
            side = 1 if sx > 0 else -1
            want = (sx + side * 2.6, sy, math.pi if side > 0 else 0.0)
        dxy = math.hypot(end[0] - want[0], end[1] - want[1])
        dth = abs(((end[2] - want[2] + math.pi) % (2 * math.pi)) - math.pi)
        ok = "OK" if (dxy < 0.25 and math.degrees(dth) < 3) else "OFF"
        print(f"  [{ok}] {kind:14s} bay ({sx:+.1f}, {sy:.1f}) -> "
              f"{len(segs)} segments, ends ({end[0]:+.2f}, {end[1]:+.2f}) "
              f"@ {math.degrees(end[2]):+.0f} deg | "
              f"position error {dxy:.3f} m, heading error "
              f"{math.degrees(dth):.2f} deg")
        for sg in segs:
            print(f"        {sg}")
    print("\nSELFTEST DONE")


if __name__ == "__main__":
    selftest()
