"""
scene - make the models cooperate instead of answering separately.

Before this, each model produced its own output in its own shape and
nothing reconciled them. This builds one scene representation per frame,
runs only the models the camera view justifies, and - the part that
matters most - **records disagreement rather than resolving it silently**.

Three ideas carry the design.

**The camera view decides which models are meaningful.** Lane geometry
and ego-motion are statements about where THIS car sits on the road. From
a chase camera they are nonsense, and from a cinematic shot they are worse
than nonsense because they look plausible. So the view is classified
first, and models the view cannot support are not run at all - which also
saves the time of running them.

**Disagreement is evidence.** DriveNet reports a lane offset with a
confidence; SegNet reports how much of the frame is drivable. When one is
sure there is a lane and the other sees almost no road, something is
wrong, and the useful output is "these two disagree" - not whichever
number happens to be read first. Every disagreement is recorded with both
claims.

**An event needs time.** A vehicle is not "approaching" because one frame
showed a bigger box; boxes are noisy. Every event here requires a minimum
number of observations and a consistent trend across them, and reports
the evidence that triggered it.

    python -m nv.scene VIDEO [--profile quality] [--seconds 20]
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Config, profile
from .schema import (KIND_LIGHT, KIND_SIGN, KIND_VEHICLE, Box, Detection)
from .track import ByteTracker
from .video import VIEW_CHASE, VIEW_EXTERNAL, VIEW_FORWARD, classify_view, frames, probe


@dataclass
class SceneFrame:
    frame: int
    t: float
    camera_view: str
    road: dict = field(default_factory=dict)
    objects: list = field(default_factory=list)
    traffic_signs: list = field(default_factory=list)
    traffic_lights: list = field(default_factory=list)
    ego: dict = field(default_factory=dict)
    disagreements: list = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)

    def to_dict(self):
        return {"frame": self.frame, "t": round(self.t, 3),
                "camera_view": self.camera_view,
                "road": self.road,
                "objects": [d.to_dict() for d in self.objects],
                "traffic_signs": [d.to_dict() for d in self.traffic_signs],
                "traffic_lights": [d.to_dict() for d in self.traffic_lights],
                "ego": self.ego,
                "disagreements": self.disagreements,
                "timings_ms": self.timings_ms}


class ScenePipeline:
    """Loads nothing until it is needed, and skips what the view forbids."""

    # Below this, the view classifier is not confident enough to justify
    # running ego-vehicle geometry as if the answer were settled.
    VIEW_CONF_MIN = 0.6

    def __init__(self, cfg: Config | None = None, view=None, verbose=True,
                 view_conf=1.0, view_reason=""):
        self.cfg = cfg or Config()
        self.view = view
        self.view_conf = float(view_conf)
        self.view_reason = view_reason
        self.verbose = verbose
        self._drive = self._seg = self._spot = self._sign = None
        self._light = self._det = self._sem = self._depth = None
        self._gp = None
        self._egom = None
        self.yaw_series = []        # (t, yaw degrees, flow proxy)
        self.tracker = ByteTracker(
            high_thr=self.cfg.tracking.high_thr,
            low_thr=self.cfg.tracking.low_thr,
            iou_thr=self.cfg.tracking.iou_thr,
            max_misses=self.cfg.tracking.max_misses,
            min_hits=self.cfg.tracking.min_hits)
        self.unavailable = {}

    # -- lazy loaders; each records why it could not load, once
    def _get(self, name, build):
        cur = getattr(self, f"_{name}")
        if cur is not None or name in self.unavailable:
            return cur
        try:
            cur = build()
        except Exception as e:
            self.unavailable[name] = f"{type(e).__name__}: {e}"
            if self.verbose:
                print(f"  {name}: unavailable ({self.unavailable[name]})")
            return None
        setattr(self, f"_{name}", cur)
        return cur

    def drive(self):
        from .drivenet import Driver
        return self._get("drive", Driver)

    def seg(self):
        from .segnet import Segmenter
        return self._get("seg", Segmenter)

    def spotter(self):
        from .spotnet import Spotter
        return self._get("spot", lambda: Spotter(
            thr=self.cfg.signs.spot_thr, verbose=False,
            scales=list(self.cfg.signs.spot_scales)))

    def signmodel(self):
        from .infer import SignModel
        return self._get("sign", lambda: SignModel(verbose=False))

    def lightreader(self):
        """LightNet. The audit found this declared and never loaded: lights
        got a box from SpotNet and no STATE, which meant the
        traffic_light_changed event read a constant label and could never
        fire. A reported capability that was dead in the fused pipeline."""
        from .lights import LightReader
        return self._get("light", lambda: LightReader(verbose=False))

    def ego(self, W, H):
        """Ego-motion. Also disconnected: analyze.py used it, scene.py did
        not, so 'is the vehicle turning or stopping' was unavailable in the
        fused output."""
        if self._egom is not None:
            return self._egom
        from .egomotion import EgoMotion
        try:
            self._egom = EgoMotion(W, H, hfov=self.cfg.input.fov or 95.0)
        except Exception as e:
            self.unavailable["egomotion"] = f"{type(e).__name__}: {e}"
            return None
        return self._egom

    def semantic(self):
        from .semantic import SemanticSegmenter
        c = self.cfg.semantic
        path = c.weights if os.path.isabs(c.weights) else os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            c.weights)

        def build():
            m = SemanticSegmenter(path=path, size=c.size)
            if not m.available:
                raise FileNotFoundError(
                    f"no SegFormer weights at {path} - export with "
                    f"tools/export_onnx.py")
            return m.load()
        return self._get("sem", build)

    def depth(self):
        from .depth import DepthEstimator
        c = self.cfg.depth
        path = c.weights if os.path.isabs(c.weights) else os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            c.weights)

        def build():
            m = DepthEstimator(path=path)
            if not m.available:
                raise FileNotFoundError(
                    f"no MiDaS weights at {path} - export with "
                    f"tools/export_onnx.py")
            return m.load()
        return self._get("depth", build)

    def ground(self, W, H, foe_y=None):
        """Ground plane, with pitch measured from the footage where the
        view classifier found a focus of expansion. Measuring it rather
        than assuming it roughly halves the range uncertainty and removes
        the need for a per-game preset."""
        if self._gp is not None:
            return self._gp
        from .depth import GroundPlane
        c = self.cfg.depth
        fov = self.cfg.input.fov or 75.0
        if c.pitch_deg is None and foe_y is not None:
            self._gp = GroundPlane.from_foe(W, H, foe_y, hfov=fov,
                                            cam_h=c.cam_height_m)
            self._gp_source = "pitch measured from the flow focus"
        else:
            self._gp = GroundPlane(W, H, hfov=fov, cam_h=c.cam_height_m,
                                   pitch_deg=c.pitch_deg or 0.0)
            self._gp_source = ("pitch from config" if c.pitch_deg is not None
                               else "pitch assumed level")
        return self._gp

    def detector(self):
        from .detect import ObjectDetector
        o = self.cfg.objects
        path = o.weights if os.path.isabs(o.weights) else os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            o.weights)

        def build():
            d = ObjectDetector(path=path, kind=o.arch, conf=o.conf)
            if not d.available:
                raise FileNotFoundError(
                    f"no detector weights at {path} - see nv/detect.py")
            return d.load()
        return self._get("det", build)

    # ------------------------------------------------------------- frame
    def step(self, frame, idx, t, view) -> SceneFrame:
        sf = SceneFrame(frame=idx, t=t, camera_view=view)
        H, W = frame.shape[:2]
        # Part 7: an uncertain camera classification must not be applied as
        # though it were settled. A forward verdict at 0.45 confidence is a
        # guess, and ego-lane geometry built on a guess looks exactly as
        # authoritative as one built on a measurement. So the geometry
        # still runs - it is the best available answer - but everything it
        # produces is marked provisional and the reason travels with it.
        certain = self.view_conf >= self.VIEW_CONF_MIN
        allow_ego = view == VIEW_FORWARD
        sf.road["camera_view_confidence"] = round(self.view_conf, 2)
        if not certain:
            sf.road["camera_view_warning"] = (
                f"view classified as '{view}' at only "
                f"{self.view_conf:.2f} confidence ({self.view_reason}); "
                f"ego-vehicle geometry below is PROVISIONAL")

        # --- road: segmentation (any view) and lane geometry (forward only)
        #
        # SegNet runs unless SegFormer is doing the same job. Running both
        # is only justified when explicitly comparing them, because they
        # segment the same pixels.
        drivable = None
        # SegFormer supersedes SegNet only when it can ACTUALLY run. The
        # first version of this check looked at the enabled flag alone, so
        # a profile with SegFormer switched on but its weights missing
        # suppressed SegNet and then failed to load SegFormer - leaving the
        # pipeline with no segmentation at all and no error. Degrading to
        # the lighter model is the whole point of having a tier.
        sem_ready = False
        if self.cfg.semantic.enabled:
            from .semantic import SemanticSegmenter
            c = self.cfg.semantic
            pth = c.weights if os.path.isabs(c.weights) else os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                c.weights)
            sem_ready = SemanticSegmenter(path=pth).available
        superseded = sem_ready and not self.cfg.semantic.compare_with_segnet
        run_segnet = self.cfg.lane.seg_enabled and not superseded
        if superseded and "segnet_tier" not in self.unavailable:
            self.unavailable["segnet_tier"] = (
                "not run: SegFormer is the active segmentation tier "
                "(set semantic.compare_with_segnet to run both)")
        if (self.cfg.semantic.enabled and not sem_ready
                and "semantic_fallback" not in self.unavailable):
            self.unavailable["semantic_fallback"] = (
                "SegFormer weights absent, so SegNet remains the active "
                "segmentation tier")
        if run_segnet:
            sg = self.seg()
            if sg is not None:
                t0 = time.perf_counter()
                m = sg(frame, full=False)
                sf.timings_ms["segnet"] = round(
                    (time.perf_counter() - t0) * 1000, 1)
                drivable = float((m == 1).mean())
                sf.road["drivable_fraction"] = round(drivable, 4)
                sf.road["marking_fraction"] = round(float((m == 2).mean()), 4)
                sf.road["source"] = "segnet"

        lane_conf = None
        if self.cfg.lane.enabled and allow_ego:
            dv = self.drive()
            if dv is not None:
                t0 = time.perf_counter()
                r = dv(frame)
                sf.timings_ms["drivenet"] = round(
                    (time.perf_counter() - t0) * 1000, 1)
                lane_conf = r["lane_conf"]
                if not certain:
                    sf.road["lane_geometry_status"] = "provisional"
                sf.road["lane_offset_m"] = round(r["e"], 3)
                sf.road["heading_error_deg"] = round(np.degrees(r["psi"]), 2)
                sf.road["curvature_1_per_m"] = round(r["kappa"], 5)
                sf.road["lane_confidence"] = round(lane_conf, 3)
                # Lane COUNT is not something any model here measures.
                # Reporting a number would be invention.
                sf.road["lane_count"] = None
                sf.ego["free_space_m"] = round(r["free"], 1)
                sf.ego["free_space_note"] = (
                    "13.3 m mean absolute error on held-out data - "
                    "not reliable for braking")
        elif self.cfg.lane.enabled:
            sf.road["lane_geometry"] = (
                f"not computed: ego-lane geometry is undefined from a "
                f"'{view}' camera")

        # --- the two road models disagreeing is information, not noise
        if drivable is not None and lane_conf is not None:
            if lane_conf > 0.6 and drivable < 0.05:
                sf.disagreements.append({
                    "about": "road present",
                    "drivenet": f"lane confidence {lane_conf:.2f}",
                    "segnet": f"drivable {drivable*100:.1f}% of frame",
                    "resolution": "none - both reported"})
            elif lane_conf < 0.3 and drivable > 0.25:
                sf.disagreements.append({
                    "about": "lane visible",
                    "drivenet": f"lane confidence {lane_conf:.2f}",
                    "segnet": f"drivable {drivable*100:.1f}% of frame",
                    "resolution": "none - both reported"})

        # --- signs
        # Light boxes SpotNet happens to find are a bonus for LightNet, not
        # a prerequisite: LightNet has its own lamp-and-housing search.
        light_boxes = []
        if self.cfg.signs.enabled:
            sp = self.spotter()
            sm = self.signmodel()
            if sp is not None:
                t0 = time.perf_counter()
                if self.cfg.signs.roi_tiles:
                    from .roi import detect_tiled
                    raw = detect_tiled(frame, sp,
                                       band=tuple(self.cfg.signs.roi_band),
                                       overlap=self.cfg.signs.roi_overlap,
                                       max_tiles=self.cfg.signs.roi_max_tiles)
                else:
                    raw = sp(frame)
                sf.timings_ms["spotnet"] = round(
                    (time.perf_counter() - t0) * 1000, 1)
                for d in raw:
                    x, y, w, h = d["bbox"]
                    if d.get("name") == "light":
                        light_boxes.append((x, y, w, h))
                        continue
                    sf.traffic_signs.append(Detection(
                        kind=KIND_SIGN, label=str(d.get("name", "sign")),
                        conf=float(d.get("score", 0.5)), frame=idx, t=t,
                        model="spotnet",
                        box=Box.from_pixels(x, y, w, h, W, H)))
                # classify what was found
                if sm is not None and sf.traffic_signs:
                    crops = []
                    for det in sf.traffic_signs:
                        x, y, w, h = det.box.scaled(W, H)
                        p = int(0.12 * max(w, h))
                        cr = frame[max(0, y - p):y + h + p,
                                   max(0, x - p):x + w + p]
                        crops.append(cr if cr.size else
                                     np.zeros((8, 8, 3), np.uint8))
                    t0 = time.perf_counter()
                    r = sm.predict(crops)
                    sf.timings_ms["signnet"] = round(
                        (time.perf_counter() - t0) * 1000, 1)
                    for i, det in enumerate(sf.traffic_signs):
                        name = str(r["name"][i])
                        c = float(r["conf"][i])
                        s = float(r["signness"][i])
                        det.extra["signness"] = round(s, 3)
                        det.extra["class_confidence"] = round(c, 3)
                        committed = (s >= self.cfg.signs.signness_min
                                     and c >= self.cfg.signs.conf_min)
                        det.label = name if committed else "unidentified"
                        det.novel = not committed
                        if not committed:
                            # the honest state: something sign-shaped is
                            # there and the classifier will not commit
                            det.extra["why"] = (
                                f"looks like a sign ({s:.2f}) but no class "
                                f"reached {self.cfg.signs.conf_min} "
                                f"(best {name} at {c:.2f})")
                    # DigitNet reads the number inside a speed-limit sign.
                    # Also previously unreachable from this pipeline.
                    want = [i for i, d in enumerate(sf.traffic_signs)
                            if d.label.startswith("speed_limit")]
                    if want and getattr(sm, "digits", None) is not None:
                        t0 = time.perf_counter()
                        vals, vc = sm.read_speed([crops[i] for i in want])
                        sf.timings_ms["digitnet"] = round(
                            (time.perf_counter() - t0) * 1000, 1)
                        # A confidence gate is not optional here. Fed pure
                        # noise, the digit reader returns "80" at 0.345
                        # confidence - a plausible speed limit invented from
                        # static. Without this gate the pipeline would
                        # publish speed_limit_80 for it.
                        DIGIT_MIN = 0.60
                        for k, i in enumerate(want):
                            v = int(vals[k])
                            cf = float(vc[k])
                            d = sf.traffic_signs[i]
                            if v > 0 and cf < DIGIT_MIN:
                                d.extra["speed_value"] = None
                                d.extra["speed_conf"] = round(cf, 3)
                                d.extra["speed_note"] = (
                                    f"digits read as {v} but only at {cf:.2f} "
                                    f"confidence (needs {DIGIT_MIN}); the "
                                    f"number is NOT reported")
                            elif v > 0:
                                d.extra["speed_value"] = v
                                d.extra["speed_conf"] = round(cf, 3)
                                d.label = f"speed_limit_{v}"
                            else:
                                d.extra["speed_value"] = None
                                d.extra["speed_note"] = (
                                    "a speed-limit sign whose number could "
                                    "not be read")

        # --- traffic lights, INDEPENDENT of sign detection.
        #
        # This block used to sit inside `if signs.enabled`, which meant
        # turning sign detection off silently turned traffic lights off
        # too - verified by test: signs off gave zero lights on a clip with
        # 29 of them. The per-model switches were therefore not actually
        # independent. LightNet finds its own candidates and only uses
        # SpotNet's boxes as extra hints, so it belongs out here.
        if self.cfg.lights.enabled:
            lr = self.lightreader()
            if lr is not None:
                from . import lights as LT
                t0 = time.perf_counter()
                try:
                    heads = LT.detect(frame, lr, extra=light_boxes)
                except Exception as e:
                    heads = []
                    self.unavailable.setdefault(
                        "lightnet_step", f"{type(e).__name__}: {e}")
                sf.timings_ms["lightnet"] = round(
                    (time.perf_counter() - t0) * 1000, 1)
                if not self.cfg.signs.enabled and "lightnet_solo" not in \
                        self.unavailable:
                    # Measured: on a clip where LightNet found 7 lights
                    # with SpotNet's boxes as hints, it found 0 without
                    # them. Its own lamp-and-housing search is weak on
                    # real footage. The switch is independent; the
                    # capability is not, and saying so is the difference
                    # between a limitation and a silent failure.
                    self.unavailable["lightnet_solo"] = (
                        "LightNet is running WITHOUT detector hints "
                        "(sign detection is off); its standalone lamp "
                        "search finds far fewer lights - enable signs for "
                        "usable light detection")
                for hd in heads:
                    x, y, w, h = hd["bbox"]
                    sf.traffic_lights.append(Detection(
                        kind=KIND_LIGHT,
                        label=str(hd.get("state", "unknown")),
                        conf=float(hd.get("conf", 0.5)),
                        frame=idx, t=t, model="lightnet",
                        box=Box.from_pixels(x, y, w, h, W, H),
                        extra={"housing": round(
                            float(hd.get("housing", 0.0)), 3)}))
        elif light_boxes:
            for (x, y, w, h) in light_boxes:
                sf.traffic_lights.append(Detection(
                    kind=KIND_LIGHT, label="light_state_not_read",
                    conf=0.5, frame=idx, t=t, model="spotnet",
                    box=Box.from_pixels(x, y, w, h, W, H),
                    extra={"why": "LightNet disabled, so the box is known "
                                  "and the state is not"}))

        # --- ego motion: yaw rate and a forward-motion proxy
        if self.cfg.ego.enabled and allow_ego:
            em = self.ego(W, H)
            if em is not None:
                t0 = time.perf_counter()
                try:
                    # step() returns a DICT, not a tuple. Unpacking it as
                    # a pair silently iterated its KEYS, so every yaw was
                    # garbage and the series produced a confident
                    # "ego_stopped, degrees=0.0" event from no data at
                    # all - the exact class of fabricated output this
                    # audit is meant to catch.
                    r = em.step(frame)
                    yaw = float(r.get("yaw", float("nan")))
                    flow = float(r.get("flow", 0.0))
                except Exception as e:
                    yaw, flow = float("nan"), 0.0
                    self.unavailable.setdefault(
                        "egomotion_step", f"{type(e).__name__}: {e}")
                sf.timings_ms["egomotion"] = round(
                    (time.perf_counter() - t0) * 1000, 1)
                self.yaw_series.append((t, yaw, flow))
                sf.ego["yaw_deg_per_frame"] = (
                    None if yaw != yaw else round(float(yaw), 3))
                sf.ego["forward_motion_proxy"] = round(float(flow), 4)
                if yaw != yaw:
                    sf.ego["yaw_note"] = (
                        "not measurable in this frame - too little texture "
                        "for a reliable fit")

        # --- rich semantic classes, if the heavier model is enabled
        if self.cfg.semantic.enabled:
            sem = self.semantic()
            if sem is not None:
                t0 = time.perf_counter()
                m = sem.mask(frame, full=False)
                sf.timings_ms["segformer"] = round(
                    (time.perf_counter() - t0) * 1000, 1)
                from .semantic import GROUP_ID
                tot = m.size
                sf.road["semantic"] = {
                    g: round(float((m == gi).sum()) / tot, 4)
                    for g, gi in GROUP_ID.items()
                    if float((m == gi).sum()) / tot >= 0.002}
                sf.road["semantic_source"] = "segformer_b0_ade"
                # SegNet and SegFormer are two opinions about the same
                # pixels; where they differ markedly, say so.
                segn = sf.road.get("drivable_fraction")
                segf = sf.road["semantic"].get("drivable", 0.0)
                if segn is not None and abs(segn - segf) > 0.15:
                    sf.disagreements.append({
                        "about": "how much of the frame is drivable",
                        "segnet": f"{segn*100:.1f}%",
                        "segformer": f"{segf*100:.1f}%",
                        "resolution": "none - both reported"})

        # --- depth: relative from MiDaS, metric from geometry
        if self.cfg.depth.enabled or self.cfg.depth.ground_plane:
            if self.cfg.depth.ground_plane and allow_ego:
                gp = self.ground(W, H, foe_y=getattr(self, "_foe_y", None))
                sf.ego["ground_plane"] = {
                    "horizon_row": round(gp.horizon_row(), 1),
                    "pitch_source": getattr(self, "_gp_source", "unknown"),
                    "units": "metres",
                    "valid_for": "objects standing on a flat road"}
            elif self.cfg.depth.ground_plane:
                sf.ego["ground_plane"] = {
                    "skipped": f"needs a forward camera; this is '{view}'"}
            if self.cfg.depth.enabled:
                dp = self.depth()
                if dp is not None:
                    t0 = time.perf_counter()
                    rel = dp.relative(frame, full=False)
                    sf.timings_ms["midas"] = round(
                        (time.perf_counter() - t0) * 1000, 1)
                    sf.ego["relative_depth"] = {
                        "available": True, "metric": False,
                        "note": "inverse depth up to unknown scale and "
                                "shift - not metres"}
                    if (self.cfg.depth.calibrate_to_ground and allow_ego
                            and self._gp is not None):
                        from .depth import calibrate_to_ground
                        c = calibrate_to_ground(rel, self._gp)
                        if c:
                            sf.ego["relative_depth"]["calibration"] = c

        # --- general objects, if weights exist
        if self.cfg.objects.enabled:
            dt = self.detector()
            if dt is not None:
                t0 = time.perf_counter()
                objs = dt(frame, idx, t)
                sf.timings_ms["detector"] = round(
                    (time.perf_counter() - t0) * 1000, 1)
                # COCO contains "traffic light" and "stop sign", and this
                # project has specialised detectors for both. Reporting
                # both would double-count every light and every stop sign.
                # The specialised model wins where it is running, because
                # it also produces a STATE or a sign class; YOLO only
                # produces a box.
                drop = set()
                if self.cfg.lights.enabled:
                    drop.add("light")
                if self.cfg.signs.enabled:
                    drop.add("sign")
                kept, suppressed = [], 0
                for d in objs:
                    if d.kind in drop:
                        suppressed += 1
                        continue
                    kept.append(d)
                sf.objects = kept
                if suppressed:
                    sf.road.setdefault("notes", []).append(
                        f"{suppressed} YOLO detection(s) of lights/signs "
                        f"suppressed in favour of the specialised detectors")

        # --- one vocabulary across every detector, source labels kept
        from .taxonomy import describe, unify
        for det in sf.traffic_signs:
            det.extra["taxonomy"] = describe(det.label)
            det.extra["unified"] = unify(det.label, "neovision",
                                         conf=det.conf, kind=det.kind)
        for det in sf.traffic_lights:
            det.extra["unified"] = unify(det.label, "neovision",
                                         conf=det.conf, kind=det.kind)
        for det in sf.objects:
            det.extra["unified"] = unify(det.label, "coco", conf=det.conf,
                                         kind=det.kind)

        # --- metric range to objects resting on the road
        if self._gp is not None and allow_ego:
            for det in sf.objects + sf.traffic_signs:
                if det.box is None:
                    continue
                b = self._gp.range_to_box(det.box.scaled(W, H))
                if b is None:
                    continue
                z, lo, hi = b
                det.extra["range_m"] = round(z, 1)
                det.extra["range_band_m"] = [
                    round(lo, 1), (None if not np.isfinite(hi)
                                   else round(hi, 1))]
                det.extra["range_basis"] = (
                    "ground-plane geometry; assumes the object stands on a "
                    "flat road")

        # --- tracking, over everything that has a box
        if self.cfg.tracking.enabled:
            allb = sf.objects + sf.traffic_signs + sf.traffic_lights
            self.tracker.step(allb)
        return sf


# ===================================================================== #
#  EVENTS - only with enough temporal evidence                          #
# ===================================================================== #
class EventLog:
    """Turns tracks into events, and refuses to do so on thin evidence.

    Every rule here needs several observations and a consistent trend. A
    box that grew for one frame is noise; a box that grew across six
    observations by more than a quarter is an object getting closer. The
    numbers are deliberately conservative - a missed event is cheaper than
    an invented one."""

    MIN_OBS = 6
    APPROACH_RATIO = 1.25
    RECEDE_RATIO = 0.80

    def __init__(self):
        self.events = []
        self.notes = []
        self._seen = set()

    def _add(self, t, kind, subject, detail, evidence, observed=True,
             confidence=None, duration=None):
        """Part 8 asks for observed facts to be distinguished from inferred
        ones, and it matters here. "a box appeared" is observed. "that
        vehicle is overtaking" is an inference from box motion, and this
        system cannot see intent - only geometry. The flag says which."""
        key = (kind, subject)
        if key in self._seen:
            return
        self._seen.add(key)
        self.events.append({
            "t": round(t, 2), "event": kind, "subject": subject,
            "detail": detail, "evidence": evidence,
            "basis": "observed" if observed else "inferred",
            "confidence": confidence,
            "duration_s": duration,
            "caveat": (None if observed else
                       "inferred from motion; intent is not observable")})

    def from_tracks(self, tracks, t_end):
        for tr in tracks:
            if tr.n_obs < self.MIN_OBS:
                continue
            sid = f"{tr.majority_label()}#{tr.track_id}"
            self._add(tr.first_t, "object_entered", sid,
                      f"first seen at {tr.first_t:.2f}s",
                      f"{tr.n_obs} observations", observed=True,
                      confidence=round(min(1.0, tr.n_obs / 12.0), 2))
            if tr.last_t < t_end - 0.5:
                self._add(tr.last_t, "object_left", sid,
                          f"last seen at {tr.last_t:.2f}s",
                          f"tracked for {tr.duration:.2f}s", observed=True,
                          duration=round(tr.duration, 2))
            hs = [b.h for _, b in tr.boxes]
            if len(hs) >= self.MIN_OBS:
                a = float(np.mean(hs[:max(2, len(hs) // 4)]))
                b = float(np.mean(hs[-max(2, len(hs) // 4):]))
                if a > 1e-6:
                    ratio = b / a
                    if ratio >= self.APPROACH_RATIO:
                        self._add(tr.last_t, "approaching", sid,
                                  f"apparent size grew {ratio:.2f}x",
                                  f"{len(hs)} boxes, {a:.3f} -> {b:.3f} "
                                  f"of frame height",
                                  observed=False,
                                  confidence=round(min(1.0, (ratio - 1.0)
                                                        / 0.75), 2),
                                  duration=round(tr.duration, 2))
                    elif ratio <= self.RECEDE_RATIO:
                        self._add(tr.last_t, "receding", sid,
                                  f"apparent size shrank to {ratio:.2f}x",
                                  f"{len(hs)} boxes", observed=False,
                                  confidence=round(min(1.0, (1.0 - ratio)
                                                        / 0.4), 2),
                                  duration=round(tr.duration, 2))
            xs = [b.cx for _, b in tr.boxes]
            if len(xs) >= self.MIN_OBS:
                drift = xs[-1] - xs[0]
                if abs(drift) > 0.25 and tr.kind == KIND_VEHICLE:
                    self._add(tr.last_t, "crossed_frame", sid,
                              f"moved {drift:+.2f} across the frame",
                              f"{len(xs)} boxes", observed=True,
                              duration=round(tr.duration, 2))
        return self.events

    def from_series(self, series):
        """Events from per-frame scalars rather than tracks.

        A state change needs persistence on BOTH sides or a single
        misread frame becomes two events - red, one bad amber, red again
        reads as two changes. So a run of at least MIN_RUN frames must
        precede the change, and the new state must also hold."""
        MIN_RUN = 3
        seq = [(x["t"], x["light"]) for x in series
               if x.get("light") and x["light"] not in
               ("unknown", "light_state_not_read")]
        runs = []
        for t, st in seq:
            if runs and runs[-1][0] == st:
                runs[-1][2] += 1
                runs[-1][3] = t
            else:
                runs.append([st, t, 1, t])
        for a, b in zip(runs, runs[1:]):
            if a[2] >= MIN_RUN and b[2] >= MIN_RUN:
                self._add(b[1], "traffic_light_changed",
                          f"{a[0]}->{b[0]}", f"{a[0]} to {b[0]}",
                          f"{a[2]} frames of {a[0]} then {b[2]} of {b[0]}",
                          observed=True)
        return self.events

    def from_egomotion(self, yaw_series):
        """Turning and stopping, from the measured yaw and flow series.

        This delegates to egomotion.analyse_series, which is the module
        that already does two-threshold turn segmentation and adaptive
        stop detection - rather than re-deriving it here and getting a
        different answer from the same data."""
        rows = [(t, y, f) for (t, y, f) in yaw_series]
        if len(rows) < 6:
            return self.events
        # If most frames could not be measured, the series says nothing and
        # must not become events. Reporting "stopped" from unmeasurable
        # yaw is worse than reporting nothing.
        good = sum(1 for r in rows if r[1] == r[1])
        if good < max(6, int(0.5 * len(rows))):
            self.notes.append(
                f"ego manoeuvre events skipped: only {good}/{len(rows)} "
                f"frames gave a measurable yaw")
            return self.events
        from .egomotion import analyse_series
        times = [r[0] for r in rows]
        yaws = [(0.0 if r[1] != r[1] else r[1]) for r in rows]
        flow = [r[2] for r in rows]
        try:
            evs, _series, _cal = analyse_series(times, yaws, flow)
        except Exception:
            return self.events
        for e in evs:
            kind = str(e.get("kind") or e.get("event") or "manoeuvre")
            t0 = float(e.get("t", e.get("t_start", 0.0)))
            detail = e.get("detail") or ", ".join(
                f"{k}={v}" for k, v in e.items()
                if k not in ("kind", "event", "t", "detail"))
            self._add(t0, f"ego_{kind}", "ego_vehicle", detail,
                      f"measured over {len(rows)} analysed frames",
                      observed=False)
        return self.events


# ===================================================================== #
def analyse(video, cfg=None, seconds=None, out=None, verbose=True):
    cfg = cfg or Config()
    info = probe(video, fov=cfg.input.fov, source=cfg.input.source)
    if not info.ok:
        raise SystemExit(f"cannot read {video}: {info.error}")
    vclass = classify_view(video, info=info)
    view = cfg.input.force_view or vclass["view"]
    if verbose:
        print(f"{os.path.basename(video)}  {info.out_width}x"
              f"{info.out_height}  {info.fps_measured:.1f} fps"
              f"{'  VFR' if info.vfr else ''}")
        cf = float(vclass.get("confidence", 1.0))
        print(f"camera view: {view}  (confidence {cf:.2f}"
              f"{', UNCERTAIN - ego geometry is provisional' if cf < 0.6 else ''})")
        print(f"  because {vclass.get('reason','')[:100]}")
    pipe = ScenePipeline(cfg, view=view, verbose=verbose,
                         view_conf=float(vclass.get("confidence", 1.0)),
                         view_reason=str(vclass.get("reason", "")))
    # the flow's focus of expansion sits on the horizon for a forward
    # camera, which gives the pitch for free
    if vclass.get("foe_y_norm") is not None:
        pipe._foe_y = float(vclass["foe_y_norm"]) * info.out_height
    out_frames, series = [], []
    t0 = time.perf_counter()
    n = 0
    for idx, t, f in frames(video, stride=cfg.input.stride, info=info,
                            max_seconds=seconds or cfg.input.max_seconds,
                            scale=cfg.input.scale if cfg.input.scale != 1.0
                            else None):
        sf = pipe.step(f, idx, t, view)
        out_frames.append(sf)
        series.append({"t": t,
                       "light": (sf.traffic_lights[0].label
                                 if sf.traffic_lights else None)})
        n += 1
    wall = time.perf_counter() - t0

    log = EventLog()
    tracks = pipe.tracker.tracks()
    log.from_tracks(tracks, out_frames[-1].t if out_frames else 0.0)
    log.from_series(series)
    log.from_egomotion(pipe.yaw_series)
    _tracks_live = tracks

    stage = {}
    for sf in out_frames:
        for k, v in sf.timings_ms.items():
            stage.setdefault(k, []).append(v)
    summary = {
        "video": os.path.basename(video),
        "resolution": f"{info.out_width}x{info.out_height}",
        "fps_source": round(info.fps_measured or info.fps_nominal, 2),
        "variable_frame_rate": info.vfr,
        "camera_view": view,
        "camera_view_confidence": round(float(vclass.get("confidence", 1.0)), 2),
        "camera_view_reason": vclass.get("reason", ""),
        "camera_view_certain": bool(
            float(vclass.get("confidence", 1.0)) >= ScenePipeline.VIEW_CONF_MIN),
        "models_run": sorted(stage),
        "models_unavailable": pipe.unavailable,
        "frames_analysed": n,
        "wall_seconds": round(wall, 2),
        "analysis_fps": round(n / max(wall, 1e-9), 2),
        "ms_per_frame_by_model": {k: round(float(np.mean(v)), 1)
                                  for k, v in stage.items()},
        "tracks": len(tracks),
        "track_summary": [t.to_dict() for t in tracks][:50],
        "track_objects": tracks,
        "scene_events": log.events,
        "event_notes": log.notes,
        "n_disagreements": sum(len(s.disagreements) for s in out_frames),
    }
    if verbose:
        print(f"\n{n} frames in {wall:.1f}s  ({summary['analysis_fps']} fps)")
        for k, v in summary["ms_per_frame_by_model"].items():
            print(f"  {k:12s} {v:7.1f} ms")
        if pipe.unavailable:
            for k, v in pipe.unavailable.items():
                print(f"  {k:12s} NOT RUN - {v[:80]}")
        print(f"  tracks {len(tracks)}, "
              f"disagreements {summary['n_disagreements']}")
        print(f"\nscene events ({len(log.events)}):")
        for e in log.events[:14]:
            print(f"  {e['t']:7.2f}s  {e['event']:22s} {e['subject']:22s} "
                  f"{e['detail']}")
        if not log.events:
            print("  none with sufficient temporal evidence")
    # Live Track objects are handed back in the RETURN value for callers
    # and tests, and deliberately kept out of the dict that is written to
    # disk - a dataclass is not JSON serialisable, and putting it in the
    # summary crashed the --out path as soon as a clip actually produced a
    # track. It did not crash on a short clip, because an empty list
    # serialises fine, which is how a bug like this survives a quick test.
    if out:
        with open(out, "w") as fh:
            json.dump({"summary": {k: v for k, v in summary.items()
                                   if k != "track_objects"},
                       "frames": [s.to_dict() for s in out_frames]}, fh,
                      indent=1)
        print(f"\nwritten to {out}")
    return summary, out_frames


def selftest(fixtures="out/vtest"):
    """Integration test: are the models actually CONNECTED, and does the
    pipeline degrade honestly when they are not?

    This is deliberately an integration test rather than a unit test. The
    audit that produced it found three models - LightNet, DigitNet and
    ego-motion - present, importable, individually tested, and never
    called from the fused pipeline. Every unit test passed the whole
    time. Only running the pipeline and asking which models reported a
    timing could have caught it."""
    import os as _os
    ok, skipped = [], []
    fwd = _os.path.join(fixtures, "forward.mp4")
    chase = _os.path.join(fixtures, "chase.mp4")

    if not _os.path.exists(fwd):
        print("   [NOT TESTED] every pipeline check (needs "
              f"{fwd})")
        return False

    cfg = profile("low")
    cfg.ego.enabled = True
    cfg.semantic.enabled = False
    cfg.depth.enabled = False
    s1, frames1 = analyse(fwd, cfg, seconds=6.5, verbose=False)
    ran = set(s1["models_run"])

    # every model that should be reachable from the fused pipeline
    for name in ("spotnet", "signnet", "lightnet", "drivenet", "segnet",
                 "egomotion"):
        ok.append((f"{name} is connected to the pipeline "
                   f"({'ran' if name in ran else 'DID NOT RUN'})",
                   name in ran))

    # a model with no weights must explain itself, not crash or go quiet
    cfg2 = profile("low")
    cfg2.objects.enabled = True
    s2, _ = analyse(fwd, cfg2, seconds=1.5, verbose=False)
    un = s2["models_unavailable"]
    ok.append((f"a missing detector is reported with a reason "
               f"({list(un)[:1]})",
               any("det" in k for k in un)
               and any("weights" in str(v) for v in un.values())))

    # timestamps must be monotonic and match the frame order
    ts = [f.t for f in frames1]
    ok.append((f"timestamps are monotonic across {len(ts)} frames",
               all(b >= a for a, b in zip(ts, ts[1:]))))
    ok.append(("frame indices are monotonic",
               all(b > a for a, b in zip([f.frame for f in frames1],
                                         [f.frame for f in frames1][1:]))))

    # boxes are normalised, so they can be drawn on any resolution
    boxes = [d.box for f in frames1
             for d in (f.traffic_signs + f.traffic_lights + f.objects)
             if d.box is not None]
    ok.append((f"all {len(boxes)} boxes are normalised to 0..1",
               all(-0.01 <= b.x <= 1.01 and -0.01 <= b.y <= 1.01
                   for b in boxes)))

    # light STATE, not just a box - the capability the audit found dead
    lights = [d for f in frames1 for d in f.traffic_lights]
    states = {d.label for d in lights}
    if lights:
        ok.append((f"traffic lights carry a state, not a placeholder "
                   f"({sorted(states)})",
                   bool(states - {"light", "light_state_not_read",
                                  "unknown"})))
    else:
        skipped.append("traffic-light state (no lights in this clip)")

    # the unified vocabulary must reach every detection
    dets = [d for f in frames1
            for d in (f.traffic_signs + f.traffic_lights)]
    ok.append((f"every detection carries the unified vocabulary "
               f"({sum(1 for d in dets if 'unified' in d.extra)}/{len(dets)})",
               bool(dets) and all("unified" in d.extra for d in dets)))

    # camera uncertainty must be surfaced
    ok.append((f"camera confidence is reported "
               f"({s1.get('camera_view_confidence')})",
               s1.get("camera_view_confidence") is not None
               and "camera_view_certain" in s1))

    # the segmentation tier must not run two segmenters without being told
    cfg3 = profile("balanced")
    cfg3.semantic.enabled = True
    cfg3.semantic.compare_with_segnet = False
    s3, _ = analyse(fwd, cfg3, seconds=1.0, verbose=False)
    # SegFormer weights are absent here, so SegNet must still run
    ok.append(("with SegFormer absent, SegNet still segments "
               "(graceful fallback)", "segnet" in set(s3["models_run"])))

    # view gating: a chase camera must lose ego geometry and keep the rest
    if _os.path.exists(chase):
        s4, f4 = analyse(chase, profile("low"), seconds=2.0, verbose=False)
        r4 = set(s4["models_run"])
        ok.append((f"a chase camera does not run lane geometry "
                   f"({sorted(r4)})", "drivenet" not in r4))
        ok.append(("a chase camera still runs sign detection",
                   "spotnet" in r4))
        ok.append(("the reason is stated in the output, not just omitted",
                   any("lane_geometry" in f.road for f in f4)))
    else:
        skipped.append("chase-camera gating (needs chase.mp4)")

    # events must distinguish observed from inferred
    evs = s1.get("scene_events", [])
    if evs:
        ok.append((f"every event declares observed or inferred "
                   f"({len(evs)} events)",
                   all(e.get("basis") in ("observed", "inferred")
                       for e in evs)))
    else:
        skipped.append("event basis (no events in this short clip)")

    for msg, good in ok:
        print(f"   [{'ok' if good else 'FAIL'}] {msg}")
    for msg in skipped:
        print(f"   [NOT TESTED] {msg}")
    n = sum(1 for _, g in ok if g)
    print(f"{n}/{len(ok)} pipeline checks passed"
          + (f", {len(skipped)} NOT TESTED" if skipped else ""))
    return n == len(ok)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        raise SystemExit("usage: python -m nv.scene VIDEO "
                         "[--profile low|balanced|quality] [--seconds N]")
    if args[0] == "selftest":
        raise SystemExit(0 if selftest() else 1)
    video = args[0]
    cfg = Config()
    sec = None
    if "--profile" in args:
        cfg = profile(args[args.index("--profile") + 1])
    if "--seconds" in args:
        sec = float(args[args.index("--seconds") + 1])
    o = args[args.index("--out") + 1] if "--out" in args else None
    analyse(video, cfg, seconds=sec, out=o)
