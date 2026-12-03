"""
analyze - one command: a video in, one JSON out.

    python -m nv.analyze drive.mp4 -o drive.json

Everything the console shows comes out of that single file, and nothing in
it is recomputed later. That matters for a reason beyond tidiness: the
analysis is the slow part and the UI is the part a person iterates on, so
they have to be separable. It also means a result can be sent to someone
else, or kept and compared against a later run, without the video.

Boxes are written NORMALISED to the original frame, not in analysis pixels,
so the overlay lines up whatever resolution the clip is and whatever scale
the analysis ran at.
"""
import json
import os
import sys
import time

import cv2
import numpy as np

from . import egomotion as EM
from . import lights as LT
from . import propose as PR
from . import rules as RU
from .infer import SignModel

CONF_MIN = 0.62
SIGNNESS_MIN = 0.55
MIN_HITS = 3
MAX_GAP = 5
MIN_TRACK_SCORE = 0.70


def _iou(a, b):
    return PR.iou(a, b)


def _near(a, b, slack=1.7):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    d = ((ax + aw / 2 - bx - bw / 2) ** 2 + (ay + ah / 2 - by - bh / 2) ** 2) ** .5
    if d > slack * max(aw, ah, bw, bh):
        return False
    r = (aw * ah) / float(bw * bh + 1e-6)
    return 0.3 < r < 3.2


def _predicted(t):
    """Where this track's box should be now, carried forward at its last
    measured velocity. A sign you are driving at accelerates across the
    frame, so associating on the last seen position alone snaps one track
    in two and reports the same sign twice."""
    x, y, w, h = t["box"]
    vx, vy, vs = t.get("vel", (0.0, 0.0, 1.0))
    k = t["age"] + 1
    nw = max(4, int(w * (vs ** k)))
    nh = max(4, int(h * (vs ** k)))
    return (int(x + vx * k - (nw - w) / 2), int(y + vy * k - (nh - h) / 2),
            nw, nh)


class SignTracker:
    def __init__(self, min_hits=MIN_HITS, max_gap=MAX_GAP):
        self.tracks, self.done = [], []
        self.min_hits, self.max_gap = min_hits, max_gap
        self._id = 0

    def update(self, dets, t, fi):
        for tr in self.tracks:
            tr["age"] += 1
        for d in dets:
            hit = None
            for tr in self.tracks:
                p = _predicted(tr)
                if _iou(p, d["bbox"]) > 0.18 or _near(p, d["bbox"]):
                    hit = tr
                    break
            dim = min(d["bbox"][2], d["bbox"][3])
            if hit is None:
                self._id += 1
                hit = {"id": self._id, "box": d["bbox"], "age": 0,
                       "first_t": t, "last_t": t, "hits": 0, "votes": {},
                       "score": 0.0, "max_px": 0, "vel": (0., 0., 1.),
                       "path": [], "region": {}, "best_interior": None,
                       "best_px": 0, "first_f": fi, "last_f": fi}
                self.tracks.append(hit)
            else:
                ox, oy, ow, oh = hit["box"]
                nx, ny, nw, nh = d["bbox"]
                k = max(1, hit["age"] + 1)
                hit["vel"] = ((nx + nw / 2 - ox - ow / 2) / k,
                              (ny + nh / 2 - oy - oh / 2) / k,
                              (nw / max(ow, 1)) ** (1.0 / k))
            hit.update(box=d["bbox"], age=0, last_t=t, last_f=fi)
            hit["hits"] += 1
            hit["votes"][d["name"]] = hit["votes"].get(d["name"], 0) + d["score"]
            hit["region"][d["region"]] = hit["region"].get(d["region"], 0) + 1
            hit["score"] = max(hit["score"], d["score"])
            hit["max_px"] = max(hit["max_px"], dim)
            hit["path"].append([round(t, 2), *[int(v) for v in d["bbox"]],
                                round(float(d["score"]), 3)])
            if d.get("interior") is not None and dim > hit["best_px"]:
                hit["best_px"] = dim
                hit["best_interior"] = d["interior"]
        keep = []
        for tr in self.tracks:
            if tr["age"] > self.max_gap:
                self.done.append(tr)
            else:
                keep.append(tr)
        self.tracks = keep

    def finish(self, fps):
        all_tr = self.done + self.tracks
        out = []
        for tr in sorted(all_tr, key=lambda d: d["first_t"]):
            if tr["hits"] < self.min_hits or tr["score"] < MIN_TRACK_SCORE:
                continue
            name = max(tr["votes"], key=tr["votes"].get)
            reg = max(tr["region"], key=tr["region"].get) if tr["region"] else ""
            out.append({"id": tr["id"], "name": name,
                        "t_first": round(tr["first_t"], 2),
                        "t_last": round(tr["last_t"], 2),
                        "f_first": tr["first_f"], "f_last": tr["last_f"],
                        "hits": tr["hits"], "conf": round(tr["score"], 3),
                        "max_px": int(tr["max_px"]), "region": reg,
                        "path": tr["path"], "_interior": tr["best_interior"],
                        "value": None})
        # join fragments the tracker still dropped: same class, consecutive,
        # and the later one starts bigger than the earlier one ended, which
        # is what approaching a sign looks like
        merged = []
        for t in out:
            for p in merged:
                if p["name"] != t["name"]:
                    continue
                if not 0 <= t["t_first"] - p["t_last"] <= 1.3:
                    continue
                if t["max_px"] < p["max_px"] * 0.7:
                    continue
                p["t_last"] = t["t_last"]; p["f_last"] = t["f_last"]
                p["hits"] += t["hits"]
                p["conf"] = max(p["conf"], t["conf"])
                p["max_px"] = max(p["max_px"], t["max_px"])
                p["path"] += t["path"]
                if t["_interior"] is not None and t["max_px"] > p["max_px"] * 0.9:
                    p["_interior"] = t["_interior"]
                break
            else:
                merged.append(t)
        return merged


def analyse(video, out_json=None, stride=2, conf=CONF_MIN, scale=1.0,
            hfov=EM.DEFAULT_HFOV, drive_side="left", speed_ref=None,
            lane_csv=None, progress=None, learn_static=True, max_seconds=None,
            model_dir=None, verbose=True, use_spotter=True, spot_thr=0.30,
            spot_scales=(1.0, 1.5, 2.0)):
    t_start = time.time()
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_seconds:
        total = min(total, int(max_seconds * fps)) or int(max_seconds * fps)

    def say(frac, msg):
        if progress:
            progress(frac, msg)
        elif verbose:
            print(f"[{frac*100:5.1f}%] {msg}", flush=True)

    say(0.01, "loading models")
    model = SignModel(model_dir, verbose=verbose)
    try:
        reader = LT.LightReader(model_dir, verbose=verbose)
    except Exception as e:
        reader = None
        if verbose:
            print(f"lights: disabled ({e})")
    spotter = None
    if use_spotter:
        try:
            from .spotnet import Spotter
            # Several input scales by default. Measured on held-out real
            # photographs: one scale finds 0.246 of signs, three find
            # 0.418, and small signs (12-20 px) go from 0.40 to 0.72. The
            # cost is about 180 ms a frame more, which for offline analysis
            # is a good trade for seeing the sign at all.
            spotter = Spotter(model_dir, thr=spot_thr, verbose=verbose,
                              scales=spot_scales)
        except Exception as e:
            if verbose:
                print(f"learned detector: off ({e}) - colour proposals only")

    hud = []
    if learn_static:
        say(0.03, "learning static overlays")
        hud = PR.learn_static(video)
        say(0.06, f"{len(hud)} static region(s) ignored")

    ego = EM.EgoMotion(W, H, hfov=hfov)
    st = SignTracker()
    ht = LT.HeadTracker()
    times, yaws, flows = [], [], []
    n = 0
    analysed = 0
    sw = int(W * scale) if scale != 1.0 else W
    sh = int(H * scale) if scale != 1.0 else H
    inv = 1.0 / scale if scale != 1.0 else 1.0

    while True:
        ok, frame = cap.read()
        if not ok or (total and n >= total):
            break
        t = n / fps
        if n % stride == 0:
            analysed += 1
            e = ego.step(frame)
            times.append(t); yaws.append(e["yaw"]); flows.append(e["flow"])

            spot_signs, spot_lights = [], []
            if spotter is not None:
                try:
                    for d in spotter(frame):
                        (spot_signs if d["name"] == "sign"
                         else spot_lights).append(d["bbox"])
                except Exception:
                    pass
            work = frame if scale == 1.0 else cv2.resize(
                frame, (sw, sh), interpolation=cv2.INTER_AREA)
            ex = spot_signs
            if scale != 1.0:
                ex = [tuple(int(v * scale) for v in b) for b in spot_signs]
            cands = PR.candidates(work, hud=hud if scale == 1.0 else None,
                                  extra=PR.from_boxes(ex))
            crops, keep = [], []
            for c in cands:
                cr, m = PR.crop_of(work, c)
                if cr is None or cr.size == 0:
                    continue
                crops.append(cr); keep.append(c)
            dets = []
            if crops:
                r = model.predict(crops)
                for i, c in enumerate(keep):
                    name = str(r["name"][i])
                    if name not in model.reportable:
                        continue
                    if r["conf"][i] < conf or r["signness"][i] < SIGNNESS_MIN:
                        continue
                    if (model.nov_thr is not None
                            and r["novelty"][i] > model.nov_thr):
                        continue
                    bb = c["bbox"]
                    if scale != 1.0:
                        bb = tuple(int(v * inv) for v in bb)
                    d = {"name": name, "score": float(r["conf"][i]),
                         "bbox": bb, "region": str(r["region"][i]),
                         "novelty": float(r["novelty"][i]), "interior": None}
                    if name in ("speed_limit", "end_speed_limit"):
                        d["interior"] = PR.interior_of(work, c)
                    dets.append(d)
                dets = PR.nms(dets, thr=0.45, key=lambda d: -d["score"])
            st.update(dets, t, n)

            if reader is not None:
                lts = LT.detect(frame, reader, extra=spot_lights)
                ht.update(lts, t, n, frame.shape)

            if total and analysed % 40 == 0:
                say(0.06 + 0.82 * n / max(total, 1),
                    f"{n}/{total} frames  "
                    f"{len(st.tracks)+len(st.done)} sign tracks")
        n += 1
    cap.release()

    say(0.90, "reading speed limits")
    tracks = st.finish(fps)
    interiors = [(i, t.pop("_interior")) for i, t in enumerate(tracks)]
    todo = [(i, c) for i, c in interiors if c is not None and c.size]
    if todo and model.digits is not None:
        vals, cf = model.read_speed([c for _, c in todo])
        for (i, _), v, k in zip(todo, vals, cf):
            if v > 0 and k >= 0.45 and 5 <= v <= 150:
                tracks[i]["value"] = int(v)
                tracks[i]["value_conf"] = round(float(k), 3)
    for t in tracks:
        t.pop("_interior", None)

    say(0.93, "working out turns and stops")
    ev, series, cal = EM.analyse_series(times, yaws, flows)
    heads = LT.timeline(ht.all_tracks(), (H, W))
    kmh = None
    if speed_ref:
        kmh = EM.speed_kmh(series, speed_ref.get("kmh"), speed_ref.get("t"))

    say(0.96, "judging the drive")
    lane_rows = []
    if lane_csv and os.path.exists(lane_csv):
        import csv as _csv
        lane_rows = list(_csv.reader(open(lane_csv, encoding="utf-8",
                                          errors="replace")))

    def moving(t):
        return EM.moving_at(series, t)

    report = RU.judge(tracks, heads, ev, series, lane_rows=lane_rows,
                      speed_kmh=kmh, moving_at=moving,
                      video=os.path.basename(video))

    out = {
        "schema": 2,
        "video": {"path": os.path.abspath(video),
                  "name": os.path.basename(video),
                  "fps": round(float(fps), 3), "width": W, "height": H,
                  "frames": int(total), "duration": round(total / fps, 2)
                  if total else None},
        "run": {"stride": stride, "conf": conf, "scale": scale,
                "hfov": hfov, "drive_side": drive_side,
                "backend": model.backend,
                "detector": (spotter.backend if spotter else "off"),
                "detector_scales": (list(spot_scales) if spotter else []),
                "analysed_frames": analysed,
                "seconds": round(time.time() - t_start, 1),
                "static_regions": [[int(v) for v in b] for b in hud],
                "model_labels": len(model.labels)},
        "calibration": cal,
        "speed": {"index": series.get("speed_index", []),
                  "kmh": kmh,
                  "note": ("km/h derived from the calibration point you "
                           "supplied" if kmh else
                           "relative only - no speed calibration supplied, "
                           "so limits are reported but not enforced")},
        "signs": [{k: v for k, v in t.items()} for t in tracks],
        "lights": heads,
        "ego": ev,
        "series": series,
        "report": report,
    }
    # boxes normalised, so the overlay matches the original video exactly
    for s in out["signs"]:
        s["box_norm"] = [[p[0], round(p[1] / W, 5), round(p[2] / H, 5),
                          round(p[3] / W, 5), round(p[4] / H, 5), p[5]]
                         for p in s["path"]]
    for h in out["lights"]:
        h["box_norm"] = [[d[0], round(d[3][0] / W, 5), round(d[3][1] / H, 5),
                          round(d[3][2] / W, 5), round(d[3][3] / H, 5), d[1],
                          d[2]] for d in h["detail"]]

    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        say(1.0, f"wrote {out_json}")
    else:
        say(1.0, "done")
    return out


def summarise(res):
    r = res["report"]
    L = []
    L.append(f"{res['video']['name']}  "
             f"{res['video']['duration'] or '?'}s  "
             f"analysed in {res['run']['seconds']}s "
             f"({res['run']['backend']})")
    names = set()
    for s in res["signs"]:
        v = s.get("value")
        names.add(s["name"] + (" " + str(v) if v else ""))
    L.append("signs      %d tracked: %s" %
             (len(res["signs"]), ", ".join(sorted(names)[:14]) or "none"))
    L.append(f"lights     {len(res['lights'])} head(s); states " +
             (", ".join(sorted({sp['state'] for h in res['lights']
                                for sp in h['spans']})) or "none"))
    turns = [e for e in res["ego"] if e["event"] != "stopped"]
    stops = [e for e in res["ego"] if e["event"] == "stopped"]
    L.append(f"manoeuvres {len(turns)} turn(s), {len(stops)} stop(s)  "
             f"[{res['calibration']['note']}]")
    for e in turns:
        L.append(f"             {e['t_start']:>6.1f}s  {e['event']:<12}"
                 f"{e['degrees']:>7.0f} deg")
    L.append(f"faults     {r['counts']}")
    for f in r["findings"]:
        L.append(f"  [{f['severity'][:4].upper()}] {f['t']:>6.1f}s  "
                 f"{f['title']}")
        L.append(f"            {f['detail']}")
    for u in r["not_judged"]:
        L.append(f"  [----] {u['t']:>6.1f}s  not judged: {u['text']}")
    for g in r["good"]:
        L.append(f"  [ OK ] {g['t']:>6.1f}s  {g['text']}")
    L.append(f"score      {r['score']}/{r['max']} ({r['percent']}%)  "
             f"{'PASS' if r['passed'] else 'FAIL'}")
    if r["immediate_failures"]:
        L.append(f"           immediate: {'; '.join(r['immediate_failures'])}")
    return "\n".join(L)


def main(argv):
    import argparse
    p = argparse.ArgumentParser(prog="nv.analyze")
    p.add_argument("video")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--conf", type=float, default=CONF_MIN)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--hfov", type=float, default=EM.DEFAULT_HFOV)
    p.add_argument("--side", default="left", choices=["left", "right"])
    p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--no-detector", action="store_true",
                   help="colour proposals only, skip the learned detector")
    p.add_argument("--spot-thr", type=float, default=0.30)
    p.add_argument("--lane-csv", default=None)
    p.add_argument("--speed-kmh", type=float, default=None,
                   help="a known speed, to calibrate the speed index")
    p.add_argument("--speed-at", type=float, default=None,
                   help="the time in seconds at which that speed was true")
    a = p.parse_args(argv)
    ref = ({"kmh": a.speed_kmh, "t": a.speed_at}
           if a.speed_kmh and a.speed_at is not None else None)
    out = a.out or os.path.splitext(a.video)[0] + ".nv.json"
    res = analyse(a.video, out, stride=a.stride, conf=a.conf, scale=a.scale,
                  hfov=a.hfov, drive_side=a.side, speed_ref=ref,
                  lane_csv=a.lane_csv, max_seconds=a.seconds,
                  use_spotter=not a.no_detector, spot_thr=a.spot_thr)
    print()
    print(summarise(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
