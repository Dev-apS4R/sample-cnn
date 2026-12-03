"""
selftest - run the whole pipeline against a drive whose answers are known.

Unit tests cover the rules engine; this covers everything else at once,
which is the only way to catch the failures that live between stages - a
tracker that splits one sign into three, a yaw sign convention that is
inverted, boxes that are normalised against the wrong frame size. Each of
those passes every component test and ruins the output.

What it scores:

    signs        of the signs actually planted beside the road, how many
                 were read, and how many things were reported that were
                 never there
    turns        matched to the scripted turns by time; the angle error is
                 the number that says whether the camera model is right
    stops        the scripted halt, found or not
    lights       the scripted red span, and the change to green
    judgement    the drive has exactly ONE planted violation - a left turn
                 after a no-left-turn sign - and a correct stop at the
                 signal. Finding the first and NOT inventing a red-light
                 run for the second is the test.

This is a synthetic drive, so a good score here means the plumbing is
right. It does not mean the model is accurate on a real road; nothing
available here can measure that.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "out")


def _match_turns(truth, got, tol=3.5):
    rows, used = [], set()
    for tr in truth:
        best, bi = None, None
        for i, g in enumerate(got):
            if i in used or not g["event"].endswith(("turn", "roundabout")):
                continue
            d = abs(g["t_start"] - tr["t_start"])
            if d <= tol and (best is None or d < best):
                best, bi = d, i
        if bi is None:
            rows.append((tr, None, None))
        else:
            used.add(bi)
            rows.append((tr, got[bi], best))
    spurious = [g for i, g in enumerate(got)
                if i not in used and g["event"].endswith(("turn", "roundabout"))]
    return rows, spurious


def run(video=None, truth=None, stride=2, conf=None, seconds=None):
    from . import analyze as AZ
    video = video or os.path.join(OUT, "test_drive.mp4")
    truth = truth or os.path.splitext(video)[0] + "_truth.json"
    if not os.path.exists(video):
        print(f"no test drive at {video}\n"
              f"make one with:  python -m nv.drivegen {video}")
        return 1
    T = json.load(open(truth, encoding="utf-8"))

    kw = {}
    if conf is not None:
        kw["conf"] = conf
    res = AZ.analyse(video, os.path.splitext(video)[0] + ".nv.json",
                     stride=stride, max_seconds=seconds, **kw)

    print("\n" + "=" * 66)
    print("SELFTEST  -  pipeline against a drive with known answers")
    print("=" * 66)

    # ---------------------------------------------------------- signs
    want = {}
    for s in T["signs"]:
        want.setdefault(s["name"], []).append(s.get("value"))
    got = {}
    for s in res["signs"]:
        got.setdefault(s["name"], []).append(s.get("value"))
    found = [n for n in want if n in got]
    missed = [n for n in want if n not in got]
    extra = [n for n in got if n not in want]
    print(f"\nSIGNS   planted {len(want)} distinct, read {len(found)}")
    for n in sorted(want):
        mark = "ok  " if n in got else "MISS"
        vw = [v for v in want[n] if v is not None]
        vg = [v for v in got.get(n, []) if v is not None]
        val = ""
        if vw:
            val = f"   value planted {vw} read {vg or '-'}"
            if sorted(vw) == sorted(vg):
                val += "  ok"
            elif vg:
                val += "  WRONG"
        print(f"   {mark}  {n}{val}")
    if extra:
        print(f"   reported but never planted: {', '.join(sorted(extra))}")
    sign_recall = len(found) / max(1, len(want))

    # ---------------------------------------------------------- turns
    rows, spur = _match_turns(T["turns"], res["ego"])
    print(f"\nTURNS   scripted {len(T['turns'])}  "
          f"[{res['calibration']['note']}]")
    errs = []
    for tr, g, dt in rows:
        if g is None:
            print(f"   MISS  {tr['t_start']:6.1f}s  "
                  f"{float(tr['degrees']):+7.1f} deg")
            continue
        e = float(g["degrees"]) - float(tr["degrees"])
        errs.append(abs(e))
        same = "ok  " if abs(e) < 35 else "SIDE"
        print(f"   {same}  {tr['t_start']:6.1f}s  "
              f"truth {float(tr['degrees']):+7.1f}   "
              f"read {g['degrees']:+7.1f}  ({e:+.0f} deg, "
              f"{dt:+.1f}s)  {g['event']}")
    if spur:
        print(f"   extra turns reported: "
              f"{[(s['t_start'], round(s['degrees'])) for s in spur]}")
    turn_recall = sum(1 for _, g, _ in rows if g is not None) / max(1, len(rows))

    # ---------------------------------------------------------- stops
    stops = [e for e in res["ego"] if e["event"] == "stopped"]
    ts = T.get("stops") or []
    hit = False
    if len(ts) == 2:
        hit = any(e["t_end"] >= ts[0] - 2 and e["t_start"] <= ts[1] + 2
                  for e in stops)
    print(f"\nSTOPS   scripted {ts}   found "
          f"{[(e['t_start'], e['t_end']) for e in stops]}   "
          f"{'ok' if hit else 'MISS'}")

    # --------------------------------------------------------- lights
    spans = [sp for h in res["lights"] for sp in h["spans"]]
    tl = T.get("light_spans", [])
    saw_red = any(sp["state"] == "red" for sp in spans)
    saw_green = any(sp["state"] == "green" for sp in spans)
    want_red = any(sp["state"] == "red" for sp in tl)
    want_green = any(sp["state"] == "green" for sp in tl)
    print(f"\nLIGHTS  scripted "
          f"{[(sp['state'], sp['t_start'], sp['t_end']) for sp in tl]}")
    print(f"        read     "
          f"{[(sp['state'], sp['t_start'], sp['t_end']) for sp in spans][:6]}")
    print(f"        red {'ok' if saw_red == want_red else 'MISS'}   "
          f"green {'ok' if saw_green == want_green else 'MISS'}")

    # ------------------------------------------------------ judgement
    rep = res["report"]
    rules = [f["rule"] for f in rep["findings"]]
    print(f"\nJUDGEMENT  score {rep['score']}/{rep['max']} "
          f"({rep['percent']}%)  {'PASS' if rep['passed'] else 'FAIL'}")
    for f in rep["findings"]:
        print(f"   [{f['severity'][:4]}] {f['t']:6.1f}s  {f['title']}")
    for u in rep["not_judged"]:
        print(f"   [----] {u['t']:6.1f}s  not judged: {u['text'][:70]}")
    for g in rep["good"]:
        print(f"   [ ok ] {g['t']:6.1f}s  {g['text']}")

    checks = []
    checks.append(("planted violation found (prohibited turn)",
                   "prohibited_turn" in rules))
    checks.append(("no red-light run invented (the car did stop)",
                   "red_light_run" not in rules))
    checks.append(("no stop-sign fault invented (the car did stop)",
                   "stop_sign_not_stopped" not in rules))
    checks.append(("speed not judged without a calibration",
                   not any(r == "overspeed" for r in rules)))
    checks.append((f"most signs read ({sign_recall*100:.0f}%)",
                   sign_recall >= 0.55))
    checks.append((f"all turns found ({turn_recall*100:.0f}%)",
                   turn_recall >= 0.99))
    checks.append((f"turn angle within 35 deg "
                   f"(worst {max(errs) if errs else 0:.0f})",
                   bool(errs) and max(errs) < 35))
    checks.append(("the stop was seen", hit))

    # ---- Model A: geometry only, no video, no weights needed. Cheap, and
    # it catches the sign errors that cost two debugging rounds.
    try:
        import math as _m

        from .control import (Vehicle, plan_parallel, plan_perpendicular,
                              simulate, stanley, target_speed)
        veh = Vehicle()
        pose = (2.4, 0.0, _m.pi / 2 - 0.35)
        for _ in range(1200):
            he = ((_m.pi / 2 - pose[2] + _m.pi) % (2 * _m.pi)) - _m.pi
            pose = veh.step(pose, 9.0,
                            stanley(pose[0], he, 9.0,
                                    max_steer=veh.max_steer), 0.02)
        checks.append((f"lane controller converges from 2.4 m off "
                       f"(residual {abs(pose[0]):.3f} m)", abs(pose[0]) < 0.05))
        worst = 0.0
        for sx, sy, kind in ((3.1, 7.0, "perp"), (-3.1, 9.0, "perp"),
                             (2.6, 6.0, "par")):
            segs = (plan_parallel(sx, sy, 0.0, veh) if kind == "par"
                    else plan_perpendicular(sx, sy, 0.0, veh))
            end, _ = simulate(segs, veh)
            side = 1 if sx > 0 else -1
            want = ((sx, sy) if kind == "par" else (sx + side * 2.6, sy))
            worst = max(worst, _m.hypot(end[0] - want[0], end[1] - want[1]))
        checks.append((f"parking plans land in the bay "
                       f"(worst {worst:.3f} m)", worst < 0.25))
        checks.append(("speed law slows for bends and obstacles",
                       target_speed(1 / 12.0, 100) < target_speed(0.0, 100)
                       and target_speed(0.0, 6) < 1.0))
    except Exception as e:
        checks.append((f"Model A geometry checks ({type(e).__name__})", False))

    checks.append(("the red light was seen", saw_red == want_red))

    print("\n" + "-" * 66)
    npass = 0
    for name, ok in checks:
        print(f"   {'PASS' if ok else 'FAIL'}   {name}")
        npass += bool(ok)
    print("-" * 66)
    print(f"{npass}/{len(checks)} checks passed")
    return 0 if npass == len(checks) else 2


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    a = ap.parse_args()
    sys.exit(run(a.video, stride=a.stride, conf=a.conf, seconds=a.seconds))
