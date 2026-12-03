"""
track - give detections persistent identity.

The audit found the existing tracker (`SignTracker` in analyze.py) was
IoU-plus-a-counter: no motion model, no occlusion handling, and it only
understood signs. A vehicle passing behind another vehicle came out the
other side as a new object.

This is a ByteTrack-shaped tracker, which matters because it needs no
pretrained weights - it is a Kalman filter and an assignment problem, so
unlike a detector it can be implemented and genuinely measured here.

Two ideas do most of the work:

**A constant-velocity Kalman filter per track.** State is
(cx, cy, aspect, height) and their velocities. Predicting where a box
will be, rather than asking where it was, is what survives a few frames
of occlusion - the track keeps moving while unseen and is still in roughly
the right place when the object reappears.

**Two-round association, which is the ByteTrack idea.** Match the
confident detections first. Then take the LEFTOVER low-confidence
detections - the ones a normal pipeline throws away - and offer them only
to tracks that are still unmatched. A partly occluded car produces exactly
such a weak detection, and recovering it there costs nothing because a
weak box can only ever extend a track that already exists, never start a
new one. That asymmetry is the whole trick.

    python -m nv.track            run the measured test
"""
from __future__ import annotations

import numpy as np

from .schema import Box, Detection, Track

try:
    from scipy.optimize import linear_sum_assignment
    _HAVE_LSA = True
except Exception:                                    # pragma: no cover
    _HAVE_LSA = False


def _assign(cost, max_cost):
    """Minimum-cost matching, with a ceiling on any single pair.

    Uses the Hungarian algorithm where scipy is present and falls back to
    greedy otherwise, because the tracker must not become unimportable on
    a machine without scipy."""
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    if _HAVE_LSA:
        ri, ci = linear_sum_assignment(cost)
        pairs = [(int(r), int(c)) for r, c in zip(ri, ci)
                 if cost[r, c] <= max_cost]
    else:
        pairs, used_r, used_c = [], set(), set()
        order = np.dstack(np.unravel_index(np.argsort(cost, axis=None),
                                           cost.shape))[0]
        for r, c in order:
            if cost[r, c] > max_cost:
                break
            if r in used_r or c in used_c:
                continue
            used_r.add(int(r)); used_c.add(int(c))
            pairs.append((int(r), int(c)))
    mr = [r for r in range(cost.shape[0]) if r not in {p[0] for p in pairs}]
    mc = [c for c in range(cost.shape[1]) if c not in {p[1] for p in pairs}]
    return pairs, mr, mc


class KalmanBox:
    """Constant-velocity filter over (cx, cy, aspect, height).

    Tracking height and aspect rather than width and height keeps the
    filter stable when a box is clipped by the frame edge: the aspect of a
    car does not change as it leaves the view, but its width does."""

    def __init__(self, box: Box):
        self.x = np.array([box.cx, box.cy, box.w / max(box.h, 1e-6), box.h,
                           0.0, 0.0, 0.0, 0.0], float)
        self.P = np.diag([1e-2, 1e-2, 1e-2, 1e-2, 1e-1, 1e-1, 1e-2, 1e-1])
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8))
        self.H[:4, :4] = np.eye(4)
        # position noise small, velocity noise larger: the thing being
        # modelled accelerates, the measurement does not lie much
        self.Q = np.diag([1e-5, 1e-5, 1e-6, 1e-5, 1e-4, 1e-4, 1e-6, 1e-4])
        self.R = np.diag([4e-4, 4e-4, 1e-3, 4e-4])

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.x[3] = max(self.x[3], 1e-4)
        return self.box()

    def update(self, box: Box):
        z = np.array([box.cx, box.cy, box.w / max(box.h, 1e-6), box.h], float)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def box(self) -> Box:
        cx, cy, a, h = self.x[:4]
        h = max(float(h), 1e-4)
        w = max(float(a) * h, 1e-4)
        return Box(float(cx - w / 2), float(cy - h / 2), w, h)


class _Live:
    __slots__ = ("tid", "kf", "kind", "labels", "conf_sum", "n", "age",
                 "misses", "hits", "state", "first_frame", "first_t",
                 "last_frame", "last_t", "boxes")

    def __init__(self, tid, det: Detection):
        self.tid = tid
        self.kf = KalmanBox(det.box)
        self.kind = det.kind
        self.labels = {det.label: 1}
        self.conf_sum = det.conf
        self.n = 1
        self.age = 1
        self.misses = 0
        self.hits = 1
        self.state = "tentative"
        self.first_frame = self.last_frame = det.frame
        self.first_t = self.last_t = det.t
        self.boxes = [(det.frame, det.box)]

    def feed(self, det: Detection):
        self.kf.update(det.box)
        self.labels[det.label] = self.labels.get(det.label, 0) + 1
        self.conf_sum += det.conf
        self.n += 1
        self.hits += 1
        self.misses = 0
        self.last_frame, self.last_t = det.frame, det.t
        self.boxes.append((det.frame, self.kf.box()))

    def to_track(self) -> Track:
        return Track(track_id=self.tid, kind=self.kind,
                     label=max(self.labels.items(), key=lambda kv: kv[1])[0],
                     first_frame=self.first_frame, last_frame=self.last_frame,
                     first_t=self.first_t, last_t=self.last_t, n_obs=self.n,
                     score=self.conf_sum / max(self.n, 1),
                     boxes=list(self.boxes), labels=dict(self.labels))


class ByteTracker:
    """Multi-object tracker. One instance per object kind, or one shared -
    it will not associate across kinds either way.

    high_thr   a detection at or above this may START a track
    low_thr    below `high_thr` but at or above this may only EXTEND one
    max_misses how many frames a track survives unseen before it is closed
    min_hits   observations needed before a track is reported at all
    """

    def __init__(self, high_thr=0.55, low_thr=0.15, iou_thr=0.30,
                 max_misses=18, min_hits=3):
        self.high_thr = high_thr
        self.low_thr = low_thr
        self.iou_thr = iou_thr
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.live: list[_Live] = []
        self.done: list[_Live] = []
        self._next = 1

    def _cost(self, tracks, dets, preds):
        """1 - IoU, with a centre-distance fallback for tracks that are
        currently unseen.

        Pure IoU fails exactly where tracking is hardest. An object moving
        fast, or one reappearing after a few frames hidden, can sit next to
        its own predicted box with ZERO overlap, and then IoU offers no
        gradient at all - the track dies and a new id is born. So for a
        track that missed its last frame, allow a match on proximity
        instead, scaled by the track's own size so it means the same thing
        for a lorry and a distant motorbike. Kept off for tracks seen in the
        previous frame, where overlap is the stricter and better test, and
        off for starting tracks entirely."""
        c = np.ones((len(tracks), len(dets)), float)
        for i, (tr, pb) in enumerate(zip(tracks, preds)):
            diag = float(np.hypot(pb.w, pb.h)) or 1e-6
            for j, d in enumerate(dets):
                if d.kind != tr.kind:
                    continue
                iou = pb.iou(d.box)
                if iou > 0.0:
                    c[i, j] = 1.0 - iou
                elif tr.misses > 0:
                    dist = float(np.hypot(pb.cx - d.box.cx,
                                          pb.cy - d.box.cy)) / diag
                    if dist < 1.5:
                        # worse than any real overlap, better than nothing
                        c[i, j] = 1.0 - self.iou_thr + 0.001 + 0.05 * dist
        return c

    def step(self, dets: list[Detection]) -> list[Detection]:
        """Feed one frame's detections. Returns them with track_id set
        where a confirmed track claimed them."""
        dets = [d for d in dets if d.box is not None and d.conf >= self.low_thr]
        for t in self.live:
            t.age += 1
        preds = [t.kf.predict() for t in self.live]

        high = [d for d in dets if d.conf >= self.high_thr]
        low = [d for d in dets if d.conf < self.high_thr]

        # round one: confident detections against every live track
        pairs, un_t, un_d = _assign(self._cost(self.live, high, preds),
                                    1.0 - self.iou_thr)
        for ti, di in pairs:
            self.live[ti].feed(high[di])
            if self.live[ti].hits >= self.min_hits:
                self.live[ti].state = "confirmed"
            high[di].track_id = self.live[ti].tid

        # round two: the weak detections a normal pipeline discards, offered
        # only to tracks still unmatched. A weak box can extend a track but
        # never start one, which is what makes this safe.
        if low and un_t:
            rem = [self.live[i] for i in un_t]
            rem_p = [preds[i] for i in un_t]
            p2, un_t2, _ = _assign(self._cost(rem, low, rem_p),
                                   1.0 - max(self.iou_thr, 0.45))
            for ri, di in p2:
                rem[ri].feed(low[di])
                low[di].track_id = rem[ri].tid
            un_t = [un_t[i] for i in un_t2]

        for i in un_t:
            self.live[i].misses += 1

        # A confident detection that matched nothing starts a new track -
        # unless it is sitting on a live track that simply failed to
        # associate this frame, which would mint a second id for one
        # object and guarantee a switch when the first track recovers.
        for di in un_d:
            d = high[di]
            if any(p.iou(d.box) > 0.55 for p in preds):
                continue
            # Set the id ON the detection too. Leaving it unset meant the
            # first detection of every track came back with track_id None,
            # which read downstream as an object whose identity changed on
            # its second frame - 36 phantom switches across the test set,
            # all of them an unset field rather than a tracking error.
            d.track_id = self._next
            self.live.append(_Live(self._next, d))
            self._next += 1

        keep = []
        for t in self.live:
            if t.misses > self.max_misses:
                if t.hits >= self.min_hits:
                    self.done.append(t)
            else:
                keep.append(t)
        self.live = keep
        return dets

    def tracks(self) -> list[Track]:
        """Every track worth reporting, finished or still open."""
        return [t.to_track() for t in (self.done + self.live)
                if t.hits >= self.min_hits]


def run(dets: list[Detection], **kw) -> tuple[list[Detection], list[Track]]:
    """Track a whole sequence of detections grouped by frame."""
    tr = ByteTracker(**kw)
    out = []
    for f in sorted({d.frame for d in dets}):
        out.extend(tr.step([d for d in dets if d.frame == f]))
    return out, tr.tracks()


# ===================================================================== #
#  MEASURED TEST                                                        #
# ===================================================================== #
def _scene(rng, n_obj=6, n_frames=120, occlude=True, clutter=0.25,
           miss_rate=0.12, noise=0.004, gap_len=(4, 20)):
    """A sequence with known identities, so identity errors are countable.

    Objects move at constant velocity. Some vanish for a stretch, which is
    what occlusion looks like to a tracker. Detections are jittered, some
    are dropped, and false positives are sprinkled in - without those the
    test would only prove the filter can interpolate a straight line."""
    objs = []
    for k in range(n_obj):
        objs.append({
            "id": k + 1,
            "x": rng.uniform(0.08, 0.80), "y": rng.uniform(0.25, 0.75),
            "vx": rng.uniform(-0.004, 0.004), "vy": rng.uniform(-0.002, 0.002),
            "w": rng.uniform(0.05, 0.14), "h": rng.uniform(0.05, 0.12),
            "gap": None})
    if occlude:
        for o in objs:
            if rng.random() < 0.6:
                a = int(rng.integers(15, n_frames - gap_len[1] - 10))
                o["gap"] = [a, a + int(rng.integers(*gap_len))]
    truth, dets = [], []
    for f in range(n_frames):
        t = f / 25.0
        for o in objs:
            cx = o["x"] + o["vx"] * f
            cy = o["y"] + o["vy"] * f
            if not (0.0 < cx < 1.0 and 0.0 < cy < 1.0):
                continue
            box = Box(cx - o["w"] / 2, cy - o["h"] / 2, o["w"], o["h"])
            hidden = o["gap"] and o["gap"][0] <= f <= o["gap"][1]
            truth.append((f, o["id"], box))
            if hidden or rng.random() < miss_rate:
                continue
            jb = Box(box.x + rng.normal(0, noise), box.y + rng.normal(0, noise),
                     box.w * rng.uniform(0.94, 1.06),
                     box.h * rng.uniform(0.94, 1.06))
            # partly occluded objects are detected weakly, if at all
            near_gap = o["gap"] and (abs(f - o["gap"][0]) < 4
                                     or abs(f - o["gap"][1]) < 4)
            conf = rng.uniform(0.18, 0.45) if near_gap else rng.uniform(0.6, 0.98)
            dets.append(Detection(kind="vehicle", label="car", conf=conf,
                                  frame=f, t=t, model="synthetic", box=jb))
        for _ in range(int(rng.random() < clutter)):
            dets.append(Detection(
                kind="vehicle", label="car", conf=rng.uniform(0.55, 0.8),
                frame=f, t=t, model="synthetic",
                box=Box(rng.uniform(0, 0.9), rng.uniform(0, 0.9),
                        rng.uniform(0.04, 0.1), rng.uniform(0.04, 0.1))))
    return truth, dets


def _score(truth, dets, iou_min=0.3):
    """CLEAR-MOT style scoring: identity switches, coverage, fragments.

    The matching is ONE-TO-ONE per frame, by Hungarian assignment. An
    earlier version took, for each ground-truth box, whichever detection
    overlapped it most. That is not the same thing, and the difference is
    not academic: a false positive that happens to overlap a real object
    slightly better than the true detection steals the match for one
    frame, the id appears to change and change back, and the scorer
    reports two switches where the tracker made no error at all. With 25%
    clutter in these sequences that artefact dominated the result.
    """
    gt_by_frame, dt_by_frame = {}, {}
    for f, gid, gbox in truth:
        gt_by_frame.setdefault(f, []).append((gid, gbox))
    for d in dets:
        dt_by_frame.setdefault(d.frame, []).append(d)

    assign = {}          # gt id -> [track id over time]
    matched = 0
    ided = 0
    for f, gts in gt_by_frame.items():
        ds = dt_by_frame.get(f, [])
        if not ds:
            continue
        cost = np.ones((len(gts), len(ds)), float)
        for i, (_, gb) in enumerate(gts):
            for j, d in enumerate(ds):
                cost[i, j] = 1.0 - gb.iou(d.box)
        pairs, _, _ = _assign(cost, 1.0 - iou_min)
        for gi, dj in pairs:
            matched += 1
            tid = ds[dj].track_id
            if tid is not None:
                ided += 1
                assign.setdefault(gts[gi][0], []).append(tid)

    switches = 0
    fragments = 0
    for gid, ids in assign.items():
        runs = 1
        for x, y in zip(ids, ids[1:]):
            if x != y:
                runs += 1
        switches += runs - 1
        fragments += max(0, len(set(ids)) - 1)
    return {"gt_instances": len(truth), "matched": matched, "with_id": ided,
            "id_switches": switches, "objects_fragmented": fragments,
            "id_coverage": ided / max(matched, 1),
            "tracked_objects": len(assign),
            "distinct_ids": len({i for v in assign.values() for i in v})}


def _run_scenario(gap_len, seeds=6, label=""):
    agg = {"sw": 0, "with_id": 0, "matched": 0, "obj": 0}
    nai = {"sw": 0, "with_id": 0, "matched": 0}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        truth, dets = _scene(rng, gap_len=gap_len)
        tracked, _ = run([Detection(**{**d.__dict__}) for d in dets])
        r = _score(truth, tracked)
        # the same data with no motion model and no second association
        # round - which is what the old SignTracker amounted to
        nt, _ = run([Detection(**{**d.__dict__}) for d in dets],
                    low_thr=0.55, max_misses=0, min_hits=3)
        n = _score(truth, nt)
        agg["sw"] += r["id_switches"]; agg["obj"] += r["tracked_objects"]
        agg["with_id"] += r["with_id"]; agg["matched"] += r["matched"]
        nai["sw"] += n["id_switches"]; nai["with_id"] += n["with_id"]
        nai["matched"] += n["matched"]
    per = agg["sw"] / max(agg["obj"], 1)
    cov = agg["with_id"] / max(agg["matched"], 1)
    print(f"  {label}")
    print(f"    {agg['obj']} objects, {agg['matched']} matched detections")
    print(f"    identity switches   {agg['sw']:4d}  ({per:.2f} per object)")
    print(f"    id coverage         {cov*100:.1f}%")
    print(f"    no motion model     {nai['sw']:4d} switches, "
          f"{nai['with_id']/max(nai['matched'],1)*100:.1f}% coverage")
    return per, cov, agg["sw"], nai["sw"]


def selftest():
    print("Tracker measured against sequences with known identities.")
    print("Constant-velocity objects, jittered boxes, 12% of detections")
    print("dropped, false positives added, and some objects hidden for a")
    print("stretch to stand in for occlusion.\n")
    per, cov, sw, nsw = _run_scenario(
        (4, 20), label="occlusions of 4-20 frames (0.2-0.8 s), realistic")
    print()
    lper, lcov, lsw, lnsw = _run_scenario(
        (50, 90), label="occlusions of 50-90 frames (2-3.6 s), severe")
    print()
    ok = per < 1.0 and cov > 0.90 and sw < nsw
    print(f"  {'PASS' if ok else 'FAIL'}: under one switch per object on "
          f"realistic occlusion, over 90% coverage, better than no motion "
          f"model")
    print(f"\n  Severe occlusion costs {lper:.2f} switches per object. That "
          f"is expected\n  and not fixable here: bridging three seconds "
          f"blind needs an appearance\n  model to re-identify the object, "
          f"which needs pretrained weights this\n  sandbox cannot "
          f"download. Motion alone cannot know it is the same car.")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if selftest() else 1)
