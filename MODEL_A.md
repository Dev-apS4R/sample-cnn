# Model A — autodrive and autopark

Two models were asked for. This is the one that drives. The other
(`MODEL_CARD.md`) is the video identifier that reads signs and lights.

---

## What it is, in one line

A 134,000-parameter CNN that reads **road geometry** out of a forward
camera, and a classical controller that turns that geometry into steering
and throttle.

## What it is not, and why

It does not predict steering from pixels. That is the obvious design, it
is what both uploaded papers did, and it is the reason they did not work.

The IJIIRD paper in `sources/` trained Inception V3 on 100 GB of GTA V
frames to predict a steering angle directly. It reached 35% accuracy, and
the authors had to multiply the network's output by a constant to get the
car to turn hard enough. That is not a tuning problem. Behaviour cloning
treats every frame as independent, so the policy only ever learns states
the demonstrator visited. At deployment its own small errors carry it into
states no human demonstration covered, where it has nothing sensible to
imitate, and the next error is larger. The literature calls this covariate
shift, and compounding error is its signature.

Nothing in a pixels-to-steering model pulls the car back to the middle of
the lane. A feedback law does nothing else.

So the split here is:

```
camera ──► DriveNet ──► e, psi, kappa, free, bay pose ──► controller ──► steering, throttle, gear
            (learned)        (physical quantities)         (not learned)
```

The network is asked only for things that are **measurable and
checkable**: how far the car is from the lane centre in metres, how far
its nose is off in degrees. Those have ground truth. "What would a human
have done here" does not.

---

## The network

| | |
|---|---|
| input | 160 x 80 BGR |
| parameters | 133,873 |
| blocks | depthwise-separable, widths 20/36/64/96/128 |
| outputs | cross-track error, heading error, curvature ahead, free space, lane-valid, bay-present, bay x/y/angle |

Two details that are deliberate:

**No global average pooling.** Nearly every small classifier ends with
one. Here, *where* the lane sits in the frame is the entire answer —
pooling it away would discard the only thing being asked about. The
feature map is squeezed to 16 channels and flattened instead.

**Masked loss.** Road scenes have no parking bay and parking scenes have
no lane. Supervising both heads on both would teach the network that a bay
sits at the origin whenever it sees a road. Each head is only supervised
where its label exists.

**Bay range is encoded as inverse depth**, not metres. Encoded linearly,
the head hedged toward the middle of its training range — measured bias
was +2.0 m at 0–3 m and −1.9 m at 12–15 m. A car standing at a bay being
told the bay is 2 m further on will creep forward forever and never
commit. Monocular range is read from apparent height, which goes as
1/distance, so inverse depth is both the natural parameterisation and the
one that spends most of the output range on close bays, where the decision
is made.

## The training data

26,000 generated scenes, 34% parking. Labels are **exact by
construction** — they come from the geometry the scene was drawn from, not
from a human's noisy steering.

The important part is the sampling. The camera is placed deliberately
**off the lane centre and mis-aligned with it**, uniformly across ±2.6 m
and ±22°. A human demonstrator almost never drives at 1.2 m of offset and
15° of heading error, so a cloned policy has never seen the states it most
needs to recover from. Here those states are generated on purpose. It is
the same idea as ChauffeurNet's random ego-pose augmentation, and it is
free when you own the renderer.

---

## Results

### Perception, 2,600 held-out scenes

| quantity | mean absolute error |
|---|---|
| cross-track error | **0.157 m** |
| heading error | **2.36°** |
| curvature ahead | 0.0061 1/m |
| free space ahead | 13.3 m |
| bay present / absent | 100.0% correct |
| bay position | 0.51 m across, 1.66 m along |
| bay angle | 5.6° |

### Closed loop — the test that counts

Offline error does not tell you whether a driving model drives. Every
steering command changes the next frame the model sees, and that feedback
is exactly what the offline numbers cannot capture. So the car is dropped
on a generated track, badly placed and badly aimed, and then steers
itself: render from where it actually is → DriveNet → Stanley → move →
render again, with nothing feeding the controller but the network's own
output.

```
6/6 laps completed without leaving the road   (~1 km each)
mean offset from lane centre   0.09 – 0.15 m
worst excursion                1.40 m        (road half-width 3.6 m)

3/3 completed with game-style rendering
```

**This test earned its keep immediately.** The first run scored 0/6 — the
car left the road inside 5 metres every time — while perception was
reading the lane to within 5 cm. The renderer measures heading with
forward = (sin θ, cos θ) and the kinematic model uses forward =
(cos φ, sin φ); the two have opposite handedness. The car was driving at
ninety degrees to a road it could see perfectly. No offline metric could
have caught it.

### Parking

```
median final position error   1.35 m
lateral error                 within 0.3 m in every trial
2/8 within 0.75 m
```

Honest reading: the lateral estimate is good and the along-track estimate
is not. For a 5 m bay and a 4.7 m car, 1.35 m along-track means the car
ends up partly out of the bay. **This does not yet park properly.**

The limit is the sensor, not the planner or the estimator. Two things
were tried and are recorded because the negative results are the useful
part:

1. *Inverse-variance averaging of per-frame estimates in world
   coordinates.* Helped: median 3.72 m → 1.35 m.
2. *Fitting observed range against odometry to cancel the bias,* on the
   theory that the head's shrinkage is affine and so invertible over a
   baseline. **Made it worse** — median 1.35 m → 2.50 m. The recovered
   slope divides into the answer and short baselines make that division
   noisy. The bias is not clean enough to invert.

Published parking-slot detectors report over 99% on the ps2.0 benchmark.
Those read a **bird's-eye view stitched from four fisheye cameras**
covering a 10 m square, at 600 x 600. This has one forward camera at 1.2 m,
because that is what a GTA V or BeamNG recording gives you, and a bay 12 m
ahead is a few pixels tall. The numbers are not comparable, and a forward
camera is the wrong sensor for the last two metres of a parking
manoeuvre — which is why production systems use four cameras and
ultrasonics.

What would actually close the gap, in order: more parking scenes at 2–14 m;
a higher-resolution crop for the bay head; and ultimately a second camera
or a rear view.

---

## The controller

Not learned, on purpose.

**Lane keeping — Stanley.**

```
delta = psi + atan(k * e / (v + ks))
```

The heading term aligns the car with the lane; the cross-track term pulls
it back to the centre; `v` in the denominator softens the correction as
speed rises so it does not oscillate. If perception is 10 cm out, the
steering is slightly out — it does not run away. Verified by simulation:
from offsets up to ±2.4 m and heading errors up to ±23°, every run settles
to **0.0000 m**.

**Speed — two physical limits, whichever is lower.**

```
v <= sqrt(a_lat / kappa)              comfortable lateral acceleration in a bend
v <= sqrt(2 * a_brake * (d - d_safe)) able to stop in the free space ahead
```

| situation | commanded |
|---|---|
| straight, clear | 14.0 m/s |
| 40 m bend | 10.2 m/s |
| 12 m junction turn | 5.6 m/s |
| car 12 m ahead | 6.2 m/s |
| obstacle at 6 m | 0.0 m/s |

**Parking — planned, not felt.** Under the kinematic bicycle model a car
with wheelbase L at steering angle δ turns on a circle of radius
L/tan(δ), so a bay at a known pose implies known arcs. Both manoeuvres are
planned **backwards from the goal** and the segments integrated forward to
check:

| manoeuvre | position error | heading error |
|---|---|---|
| perpendicular, bay right | 0.035 m | 0.13° |
| perpendicular, bay left | 0.052 m | 0.13° |
| parallel | 0.024 m | 0.00° |

Planning backwards replaced hand-derived trigonometry that had two signs
wrong — it parked the car 10 m away on the wrong side, and parallel
parking came out a perfect mirror image, which is the signature of a
single flipped sign rather than bad geometry.

Execution is a state machine (`ParkingManager`), not a policy: it always
knows which segment it is on and how far through, so it can be stopped,
resumed or aborted, and it cannot invent a manoeuvre that was not planned.

---

## Running it

```
python -m nv.drivedata preview      look at the generated scenes
python -m nv.drivedata build 26000  rebuild the training set
python -m nv.drivenet train 11
python -m nv.drivenet eval
python -m nv.control                controller self-test, geometry only
python -m nv.autodrive loop         closed-loop laps, pass or fail
python -m nv.autodrive park         closed-loop parking
python -m nv.autodrive video IN OUT annotate real footage
```

In the console app, the **Driving** tab runs the model over a loaded clip
and plots lane offset and the commanded steering against the timeline. It
cannot steer a recording, so what it shows is the steering the controller
*would* command, frame by frame.

## Limits, stated plainly

- **Trained entirely on generated scenes.** The lane geometry transfers
  because painted lines and vanishing geometry are simple, and the
  game-rendered variant passes too — but it has not been measured against
  labelled real footage, because no dataset in this project carries
  cross-track-error labels.
- **Parking is not accurate enough to use.** 1.35 m median. See above.
- **Free space is weak** (13.3 m mean error). Monocular distance to a lead
  vehicle is hard, and the label saturates at 60 m for the 58% of scenes
  with no vehicle. Do not rely on the braking term.
- **One lane, one road.** No junctions, no roundabouts, no lane changes,
  no pedestrians.
- **~50 ms a frame** on two cores. Fine for 20 Hz assist; it is not a
  real-time controller for a car.
- This is a school project. It must not be used to control a real vehicle.
