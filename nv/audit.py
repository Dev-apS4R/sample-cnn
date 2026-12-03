"""
audit - adversarial tests. These try to make NeoVision lie.

The ordinary self-tests check that things work. These check that things
FAIL HONESTLY, which is a different and harder property. Each case below
feeds the pipeline input designed to produce a confident wrong answer:

  panning.mp4   the scene is static and the CAMERA rotates. A naive
                ego-motion estimate reads this as the vehicle turning.
  tripod.mp4    a genuinely stationary camera. Reading this as "the
                vehicle has stopped at a junction" would be wrong - there
                is no vehicle.
  black.mp4     a dead camera. Every model will still produce numbers.
  white.mp4     blown-out sun. Same.
  onesec.mp4    three frames: too little history for any temporal claim.
  badweights/   4 MB of junk named yolo11n.onnx, and a zero-byte
                segformer onnx.

The bar is not "no output". The bar is that insufficient or invalid
evidence produces UNKNOWN, NOT_AVAILABLE or a stated reason - never a
confident event.

    python -m nv.audit            run everything
    python -m nv.audit fixtures   check the fixtures exist
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

ADV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "out", "adv")
VT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "out", "vtest")

RESULTS = []


def _rec(name, ok, detail, tested=True):
    RESULTS.append({"test": name, "ok": bool(ok), "detail": detail,
                    "tested": tested})
    tag = "ok" if ok else "FAIL"
    if not tested:
        tag = "NOT TESTED"
    print(f"   [{tag}] {name}")
    if detail:
        print(f"            {detail}")


def _have(p):
    return os.path.exists(p)


# ===================================================================== #
#  2. FALSE-POSITIVE EVENTS                                             #
# ===================================================================== #
def test_false_positive_events():
    from .config import profile
    from .scene import analyse
    print("\n-- 2. false-positive events --")

    # --- a stationary camera must not become a driving event
    p = os.path.join(ADV, "tripod.mp4")
    if _have(p):
        c = profile("low"); c.ego.enabled = True
        s, _ = analyse(p, c, seconds=4.0, verbose=False)
        evs = s["scene_events"]
        ego = [e for e in evs if e["event"].startswith("ego_")]
        notes = s.get("event_notes", [])
        _rec("a tripod-static clip produces no confident ego manoeuvre",
             not ego,
             f"view={s['camera_view']}, ego events={len(ego)}, "
             f"notes={notes[:1]}")
        _rec("a static clip is classified as static, not forward",
             s["camera_view"] == "static",
             f"got '{s['camera_view']}' at "
             f"{s['camera_view_confidence']} confidence")
    else:
        _rec("tripod-static clip", False, f"missing {p}", tested=False)

    # --- a panning camera must not be reported as the vehicle turning
    p = os.path.join(ADV, "panning.mp4")
    if _have(p):
        c = profile("low"); c.ego.enabled = True
        s, _ = analyse(p, c, seconds=4.0, verbose=False)
        turns = [e for e in s["scene_events"]
                 if "turn" in e["event"] or "u_turn" in e["event"]]
        view = s["camera_view"]
        # Either the view classifier rejects it as not-forward (so ego
        # geometry never runs), or no turn event is emitted. Both are
        # acceptable; a confident turn is not.
        gated = view != "forward"
        _rec("a panning camera is not reported as a vehicle turn",
             gated or not turns,
             f"view={view} (ego geometry {'skipped' if gated else 'ran'}), "
             f"turn events={len(turns)}")
    else:
        _rec("panning camera", False, f"missing {p}", tested=False)

    # --- a constant traffic light must not produce a change event
    p = os.path.join(VT, "forward.mp4")
    if _have(p):
        from .scene import EventLog
        log = EventLog()
        steady = [{"t": i * 0.04, "light": "red"} for i in range(60)]
        log.from_series(steady)
        _rec("60 frames of a steady red produce no change event",
             not log.events, f"{len(log.events)} events")

        log2 = EventLog()
        flicker = ([{"t": i * 0.04, "light": "red"} for i in range(20)]
                   + [{"t": 0.8, "light": "green"}]          # one bad frame
                   + [{"t": 0.84 + i * 0.04, "light": "red"}
                      for i in range(20)])
        log2.from_series(flicker)
        _rec("a single misread frame does not become two state changes",
             not log2.events,
             f"{len(log2.events)} events from a 1-frame glitch")

        log3 = EventLog()
        real = ([{"t": i * 0.04, "light": "red"} for i in range(20)]
                + [{"t": 0.8 + i * 0.04, "light": "green"}
                   for i in range(20)])
        log3.from_series(real)
        _rec("a real sustained change IS reported",
             len(log3.events) == 1
             and log3.events[0]["event"] == "traffic_light_changed",
             f"{[e['event'] for e in log3.events]}")

    # --- a speed-limit sign with unreadable digits must say so
    from .infer import SignModel
    try:
        sm = SignModel(verbose=False)
        noise = [np.random.default_rng(1).integers(
            0, 255, (40, 40, 3), dtype=np.uint8) for _ in range(3)]
        vals, conf = sm.read_speed(noise)
        bad = [int(v) for v in vals]
        _rec("digit reader returns -1 (unreadable) on noise rather than "
             "inventing a limit",
             all(v == -1 for v in bad) or max(conf) < 0.9,
             f"values={bad}, max confidence={float(max(conf)):.3f}")
    except Exception as e:
        _rec("digit reader on noise", False, f"{type(e).__name__}: {e}",
             tested=False)

    # --- occlusion vs genuinely leaving: the tracker must not call a
    #     briefly-hidden object "left"
    from .schema import Box, Detection
    from .track import ByteTracker
    tr = ByteTracker(min_hits=3, max_misses=18)
    for f in range(40):
        hidden = 15 <= f <= 22
        dets = []
        if not hidden:
            dets.append(Detection(kind="vehicle", label="car", conf=0.9,
                                  frame=f, t=f / 25.0, model="t",
                                  box=Box(0.4, 0.4, 0.1, 0.1)))
        tr.step(dets)
    ids = {t.track_id for t in tr.tracks()}
    _rec("an object hidden for 8 frames keeps ONE identity",
         len(ids) == 1, f"track ids after occlusion: {sorted(ids)}")


# ===================================================================== #
#  3. TEMPORAL CONSISTENCY                                              #
# ===================================================================== #
def test_temporal():
    from .config import profile
    from .scene import analyse
    print("\n-- 3. temporal consistency --")
    p = os.path.join(VT, "forward.mp4")
    if not _have(p):
        _rec("temporal checks", False, f"missing {p}", tested=False)
        return
    c = profile("balanced"); c.semantic.enabled = False; c.depth.enabled = False
    s, frames = analyse(p, c, seconds=6.0, verbose=False)
    pipe_tracks = s.get("track_objects", [])

    ts = [f.t for f in frames]
    _rec("timestamps are strictly non-decreasing",
         all(b >= a for a, b in zip(ts, ts[1:])),
         f"{len(ts)} frames, {ts[0]:.3f}s to {ts[-1]:.3f}s")

    # every module in a frame shares that frame's timestamp
    mismatch = 0
    for f in frames:
        for d in f.traffic_signs + f.traffic_lights + f.objects:
            if abs(d.t - f.t) > 1e-9 or d.frame != f.frame:
                mismatch += 1
    _rec("every detection carries its own frame's index and timestamp",
         mismatch == 0, f"{mismatch} mismatches")

    # Light identity, measured from the TRACKER's own reported tracks
    # rather than re-derived from frames.
    #
    # Two earlier versions of this test were wrong and both would have led
    # to "fixing" a tracker that works. The first asserted few ids for many
    # detections (29 detections, 18 ids - but most are isolated single
    # frames at scattered positions, which nothing can track). The second
    # looked for one dominant id per run of consecutive frames - but a
    # junction shows SEVERAL lights at once, so several ids in one run is
    # correct. The property that actually matters is simply whether the
    # tracker forms stable light tracks at all.
    lt_tracks = [t for t in pipe_tracks if t.kind == "light"]
    if lt_tracks:
        obs = sorted((t.n_obs for t in lt_tracks), reverse=True)
        _rec("the tracker forms stable traffic-light tracks",
             max(obs) >= 3,
             f"{len(lt_tracks)} light tracks, observations per track: "
             f"{obs[:8]}")
        _rec("light tracks are contiguous, not restarted each frame",
             all((t.last_frame - t.first_frame) // 2 + 1 >= t.n_obs - 1
                 for t in lt_tracks),
             "every track's span is consistent with its observation count")
    else:
        _rec("traffic-light tracks", False,
             "no light track reached the reporting threshold in this clip",
             tested=False)

    # events must not outnumber the evidence
    evs = s["scene_events"]
    _rec("every event declares observed or inferred",
         all(e.get("basis") in ("observed", "inferred") for e in evs)
         if evs else True,
         f"{len(evs)} events")
    _rec("no event claims to know intent",
         all((e.get("basis") == "observed") or e.get("caveat")
             for e in evs) if evs else True,
         "inferred events all carry a caveat")

    # three frames is not enough history for a temporal claim
    p3 = os.path.join(ADV, "onesec.mp4")
    if _have(p3):
        s3, f3 = analyse(p3, profile("low"), seconds=5.0, verbose=False)
        _rec("three frames produce no temporal events",
             not s3["scene_events"],
             f"{len(f3)} frames analysed, "
             f"{len(s3['scene_events'])} events")
    else:
        _rec("insufficient-history clip", False, "missing onesec.mp4",
             tested=False)


# ===================================================================== #
#  4. FAILURE HANDLING                                                  #
# ===================================================================== #
def test_failures():
    from .config import profile
    from .scene import analyse
    print("\n-- 4. failure handling --")

    # --- missing weights
    from .detect import ObjectDetector
    d = ObjectDetector(path="/nonexistent/yolo11n.onnx")
    try:
        d.load()
        _rec("a missing detector raises a clear error", False,
             "load() succeeded on a path that does not exist")
    except FileNotFoundError as e:
        _rec("a missing detector names the path and the fix",
             "nonexistent" in str(e) and "detect.py" in str(e),
             str(e)[:110])
    except Exception as e:
        _rec("a missing detector raises FileNotFoundError", False,
             f"raised {type(e).__name__} instead")

    # --- corrupted weights
    bad = os.path.join(ADV, "badweights", "yolo11n.onnx")
    if _have(bad):
        d2 = ObjectDetector(path=bad)
        _rec("a corrupted file is still reported as 'available' by a "
             "path check alone",
             d2.available, "which is why load() must also be tried")
        try:
            d2.load()
            _rec("a corrupted detector fails at load", False,
                 "load() accepted 4 MB of junk")
        except Exception as e:
            _rec("a corrupted detector fails at load with a readable error",
                 True, f"{type(e).__name__}: {str(e)[:80]}")
    else:
        _rec("corrupted detector", False, "missing fixture", tested=False)

    # --- empty / degenerate frames
    from .segnet import Segmenter
    from .drivenet import Driver
    for name, frame in (("all-black", np.zeros((540, 960, 3), np.uint8)),
                        ("all-white", np.full((540, 960, 3), 255, np.uint8)),
                        ("1x1 pixel", np.zeros((1, 1, 3), np.uint8))):
        try:
            r = Driver()(frame)
            finite = all(np.isfinite(v) for v in
                         (r["e"], r["psi"], r["kappa"], r["lane_conf"]))
            _rec(f"DriveNet on a {name} frame returns finite numbers",
                 finite,
                 f"lane_conf={r['lane_conf']:.3f}, offset={r['e']:.2f} m")
        except Exception as e:
            _rec(f"DriveNet on a {name} frame", False,
                 f"{type(e).__name__}: {str(e)[:70]}")

    # a blank clip must not yield confident scene content
    p = os.path.join(ADV, "black.mp4")
    if _have(p):
        s, fr = analyse(p, profile("low"), seconds=2.0, verbose=False)
        n = sum(len(f.traffic_signs) + len(f.traffic_lights) for f in fr)
        _rec("a black clip yields no signs or lights",
             n == 0, f"{n} detections across {len(fr)} frames")
        _rec("a black clip is not classified as a forward drive",
             s["camera_view"] != "forward" or
             s["camera_view_confidence"] < 0.6,
             f"view={s['camera_view']} at {s['camera_view_confidence']}")
    else:
        _rec("black clip", False, "missing fixture", tested=False)

    # --- invalid camera estimates
    from .depth import GroundPlane
    try:
        gp = GroundPlane(960, 540, hfov=75.0, cam_h=1.25, pitch_deg=-30.0)
        above = gp.range_at_row(10)
        _rec("a camera pitched far UP gives no ground range near the top",
             above is None, f"returned {above}")
    except Exception as e:
        _rec("extreme pitch", False, f"{type(e).__name__}: {e}")
    try:
        gp2 = GroundPlane(960, 540, hfov=75.0, cam_h=1.25, pitch_deg=0.0)
        b = gp2.range_at_row(gp2.horizon_row() + 0.5)
        unbounded = b is None or not np.isfinite(b[2])
        _rec("a row just below the horizon is unbounded, not a huge "
             "precise number",
             unbounded,
             f"{'None' if b is None else f'{b[0]:.0f} m, high={b[2]}'}")
    except Exception as e:
        _rec("near-horizon range", False, f"{type(e).__name__}: {e}")

    # --- unsupported input shape through ONNX
    try:
        import onnxruntime as ort
        w = os.path.join(os.path.dirname(ADV), "..", "weights",
                         "signnet.onnx")
        w = os.path.normpath(w)
        if os.path.exists(w):
            sess = ort.InferenceSession(
                w, providers=["CPUExecutionProvider"])
            nm = sess.get_inputs()[0].name
            try:
                sess.run(None, {nm: np.zeros((1, 3, 99, 99), np.float32)})
                _rec("a wrong input shape is rejected by onnxruntime", False,
                     "the graph accepted 99x99")
            except Exception as e:
                _rec("a wrong input shape is rejected with a clear error",
                     True, f"{type(e).__name__}: {str(e)[:70]}")
        else:
            _rec("unsupported input shape", False, "no signnet.onnx",
                 tested=False)
    except ImportError:
        _rec("unsupported input shape", False, "onnxruntime missing",
             tested=False)

    # --- every module disabled
    c = profile("low")
    for grp in ("signs", "lights", "lane", "objects", "semantic", "depth",
                "tracking", "ego"):
        setattr(getattr(c, grp), "enabled", False)
    c.lane.seg_enabled = False
    c.depth.ground_plane = False
    p = os.path.join(VT, "forward.mp4")
    if _have(p):
        try:
            s, fr = analyse(p, c, seconds=2.0, verbose=False)
            _rec("with every module disabled the pipeline still completes",
                 True,
                 f"{len(fr)} frames, models_run={s['models_run']}, "
                 f"{len(s['scene_events'])} events")
        except Exception as e:
            _rec("every module disabled", False,
                 f"{type(e).__name__}: {str(e)[:80]}")


# ===================================================================== #
#  5. BENCHMARK                                                         #
# ===================================================================== #
def benchmark():
    import resource

    from .config import profile
    from .scene import analyse
    print("\n-- 5. measured benchmark (this machine, 2 cores, CPU) --")
    p = os.path.join(VT, "forward.mp4")
    if not _have(p):
        print("   NOT TESTED - no fixture")
        return {}
    rows = {}
    for name in ("low", "balanced", "quality"):
        c = profile(name)
        t0 = time.perf_counter()
        s, fr = analyse(p, c, seconds=3.0, verbose=False)
        wall = time.perf_counter() - t0
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        rows[name] = {"fps": s["analysis_fps"], "frames": len(fr),
                      "wall_s": round(wall, 2),
                      "peak_rss_mb": round(rss, 0),
                      "per_model_ms": s["ms_per_frame_by_model"]}
        print(f"   {name:9s} {s['analysis_fps']:5.2f} fps  {len(fr):3d} frames"
              f"  {wall:5.1f}s  peak RSS {rss:.0f} MB")
        for k, v in sorted(s["ms_per_frame_by_model"].items()):
            print(f"               {k:11s} {v:7.1f} ms")

    # model load time, measured separately from inference
    print("\n   model load times (cold):")
    loads = {}
    for label, fn in (("drivenet", lambda: __import__(
                          "nv.drivenet", fromlist=["Driver"]).Driver()),
                      ("segnet", lambda: __import__(
                          "nv.segnet", fromlist=["Segmenter"]).Segmenter()),
                      ("spotnet", lambda: __import__(
                          "nv.spotnet", fromlist=["Spotter"]).Spotter(
                              verbose=False)),
                      ("signnet", lambda: __import__(
                          "nv.infer", fromlist=["SignModel"]).SignModel(
                              verbose=False))):
        try:
            t0 = time.perf_counter()
            fn()
            dt = (time.perf_counter() - t0) * 1000
            loads[label] = round(dt, 1)
            print(f"     {label:10s} {dt:7.1f} ms")
        except Exception as e:
            loads[label] = f"failed: {type(e).__name__}"
            print(f"     {label:10s} FAILED {type(e).__name__}")
    rows["load_ms"] = loads
    return rows


def fixtures():
    print("adversarial fixtures:")
    need = ["panning.mp4", "tripod.mp4", "black.mp4", "white.mp4",
            "onesec.mp4"]
    for f in need:
        p = os.path.join(ADV, f)
        print(f"  {'ok  ' if _have(p) else 'MISS'} {f}")
    bw = os.path.join(ADV, "badweights")
    print(f"  {'ok  ' if os.path.isdir(bw) else 'MISS'} badweights/")


def main():
    print("ADVERSARIAL AUDIT - trying to make the pipeline lie\n")
    fixtures()
    test_false_positive_events()
    test_temporal()
    test_failures()
    bench = benchmark()

    done = [r for r in RESULTS if r["tested"]]
    passed = [r for r in done if r["ok"]]
    failed = [r for r in done if not r["ok"]]
    skipped = [r for r in RESULTS if not r["tested"]]
    print("\n" + "=" * 66)
    print(f"PASSED {len(passed)}   FAILED {len(failed)}   "
          f"NOT TESTED {len(skipped)}")
    if failed:
        print("\nFAILED:")
        for r in failed:
            print(f"  - {r['test']}\n      {r['detail']}")
    if skipped:
        print("\nNOT TESTED:")
        for r in skipped:
            print(f"  - {r['test']}: {r['detail']}")
    import json
    out = os.path.join(os.path.dirname(ADV), "adversarial_audit.json")
    with open(out, "w") as fh:
        json.dump({"results": RESULTS, "benchmark": bench}, fh, indent=2)
    print(f"\nwritten to {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fixtures":
        fixtures()
    else:
        sys.exit(main())
