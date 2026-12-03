"""
rules - decides whether the driver obeyed what the camera saw.

Every rule here follows the same shape, and the shape is the point:

    a finding names the rule, the moment, the severity, WHAT WAS SEEN that
    triggered it, and what the driver should have done instead.

The evidence field is not decoration. A system that says "you ran a red
light" and cannot say which light, at what second, for how many frames, and
how sure it was, is not usable for teaching or for marking - the first time
it is wrong, and it will be wrong sometimes, nothing it says can be checked
or appealed. So each finding carries the frames it rests on, and the UI can
jump the video to them.

Two deliberate restraints:

  * a rule that cannot be decided returns "unjudged", not a guess. Overspeed
    is the standing example: a single camera gives relative speed, not km/h,
    so without a calibration point the honest output is "a 40 limit was
    posted at 01:12 and this system cannot measure whether it was exceeded",
    not an invented number.
  * every violation needs corroboration across frames. One misread frame at
    a junction must never become an accusation, so the rules consume
    BELIEVED states from the trackers, never single detections.

The eight scored elements and the pass mark are kept identical to the
existing RTO module so practical_result.csv still imports into it.
"""
import csv
import json
import os

ELEMENTS = [
    ("Vehicle checks & starting", 10),
    ("Moving off & stopping", 10),
    ("Clutch & target-speed control", 10),
    ("Reverse straight / reverse-S", 15),
    ("Parking (bay / parallel)", 15),
    ("Hill start (no roll-back)", 10),
    ("Signals, signs & right of way", 15),
    ("Observation, mirrors & reverse emergency brake", 15),
]
PASS_MARK = 70
SIGNS_ELEM = "Signals, signs & right of way"
OBS_ELEM = "Observation, mirrors & reverse emergency brake"
STOP_ELEM = "Moving off & stopping"
SPEED_ELEM = "Clutch & target-speed control"

# how long a sign stays in force for the purpose of judging the next action
WINDOW_TURN = 6.0
# A STOP sign is an instruction about what happens AHEAD. It leaves the top
# or the side of the frame several seconds before the car reaches the line -
# measured on a test drive, 5.8 s before - so the stop is looked for FORWARD
# of the sign, not behind it. Looking backwards produced a "did not stop"
# against a drive that stopped perfectly.
STOP_LOOK_BACK = 1.5
STOP_LOOK_AHEAD = 10.0

TURN_SIGN = {
    "no_left_turn": "left_turn",
    "no_right_turn": "right_turn",
    "no_u_turn": "u_turn",
}
MANDATORY = {
    "turn_left_ahead": "left_turn",
    "turn_right_ahead": "right_turn",
    "ahead_only": "straight",
}


def _dedupe(findings, window=12.0):
    """One event, one finding. A sign or a signal head that the tracker
    split into pieces would otherwise be charged once per piece."""
    out = []
    for f in findings:
        prev = next((g for g in out if g["rule"] == f["rule"]
                     and abs(g["t"] - f["t"]) <= window), None)
        if prev is None:
            out.append(f)
        else:
            prev["evidence"].setdefault("also_at", []).append(f["t"])
    return out


def _f(rule, severity, t, title, detail, teach, element=None, penalty=0,
       evidence=None, immediate=False):
    return {"rule": rule, "severity": severity, "t": round(float(t), 2),
            "title": title, "detail": detail, "teach": teach,
            "element": element, "penalty": penalty,
            "evidence": evidence or {}, "immediate": bool(immediate)}


# ===================================================================== #
#  INDIVIDUAL RULES                                                     #
# ===================================================================== #
def rule_red_light(heads, series, moving_at, findings, notes):
    """Ran a red light.

    Requires all of: a head whose BELIEVED state was red; the car moving
    throughout; and the head having grown large and then left the frame,
    which is what driving past a signal looks like. A red light seen at a
    distance and then stopped for produces a 'stopped at red' note, not a
    violation."""
    for hd in heads:
        reds = [s for s in hd["spans"] if s["state"] == "red"]
        if not reds:
            continue
        close = hd["max_area_frac"] >= 0.0016
        # Did the car actually go PAST this head? A signal driven under
        # leaves through the top or a side of the frame. Without this test
        # every tracking dropout while the light was red became an
        # accusation - measured, two per clip.
        exited = bool(set(hd.get("exit_edges") or []) &
                      {"top", "left", "right"})
        for sp in reds:
            dur = sp["t_end"] - sp["t_start"]
            if dur < 0.35:
                continue
            mv_start = moving_at(sp["t_start"])
            mv_end = moving_at(sp["t_end"])
            passed = close and exited and hd["t_end"] - sp["t_end"] <= 1.2
            if mv_start and mv_end and passed:
                findings.append(_f(
                    "red_light_run", "critical", sp["t_start"],
                    "Went through a red light",
                    f"Signal read red from {sp['t_start']:.1f}s to "
                    f"{sp['t_end']:.1f}s and the vehicle kept moving past it.",
                    "Stop behind the stop line and wait for green. Running a "
                    "red light is an immediate fail in a driving test and the "
                    "most dangerous single fault at a junction.",
                    element=SIGNS_ELEM, penalty=15, immediate=True,
                    evidence={"head_id": hd["id"], "red_from": sp["t_start"],
                              "red_to": sp["t_end"],
                              "head_last_seen": hd["t_end"],
                              "head_size_frac": hd["max_area_frac"],
                              "left_frame_at": hd.get("exit_edges"),
                              "frames": hd["detail"][:40]}))
            elif not mv_end and close:
                notes.append({
                    "t": sp["t_start"], "kind": "stopped_at_red",
                    "text": f"Stopped correctly for a red light at "
                            f"{sp['t_start']:.1f}s."})
        ambers = [s for s in hd["spans"] if s["state"] == "amber"]
        for sp in ambers:
            if (hd["max_area_frac"] >= 0.0016 and exited
                    and moving_at(sp["t_end"])
                    and hd["t_end"] - sp["t_end"] <= 1.0):
                findings.append(_f(
                    "amber_crossed", "advisory", sp["t_start"],
                    "Crossed on amber",
                    f"Signal was amber from {sp['t_start']:.1f}s and the "
                    f"vehicle continued through.",
                    "Amber means stop unless stopping would be unsafe. "
                    "Whether this was acceptable depends on how close you "
                    "were when it changed, which a single camera cannot "
                    "measure - treat it as a prompt to review the clip.",
                    element=None, penalty=0,
                    evidence={"head_id": hd["id"], "amber_from": sp["t_start"],
                              "amber_to": sp["t_end"]}))


def rule_stop_sign(signs, ego_events, series, findings, notes):
    """Failure to stop at a STOP sign."""
    stops = [e for e in ego_events if e["event"] == "stopped"]
    for s in signs:
        if s["name"] != "stop":
            continue
        if s.get("max_px", 0) < 26:
            continue                      # never got close enough to be ours
        tp = s["t_last"]
        did = [e for e in stops
               if e["t_end"] >= s["t_first"] - STOP_LOOK_BACK
               and e["t_start"] <= tp + STOP_LOOK_AHEAD]
        if did:
            notes.append({"t": tp, "kind": "stopped_at_stop_sign",
                          "text": f"Stopped for the STOP sign at {tp:.1f}s."})
            continue
        findings.append(_f(
            "stop_sign_not_stopped", "critical", tp,
            "Did not stop at a STOP sign",
            f"A STOP sign was tracked up to {tp:.1f}s "
            f"({s.get('max_px', 0)} px at its largest) and no stationary "
            f"period was detected around it.",
            "A STOP sign requires the vehicle to come to a complete halt at "
            "the line, not merely slow down, even when the road looks clear.",
            element=STOP_ELEM, penalty=8, immediate=True,
            evidence={"sign": s["name"], "t_first": s["t_first"],
                      "t_last": s["t_last"], "max_px": s.get("max_px"),
                      "conf": s.get("conf")}))


def rule_give_way(signs, ego_events, series, findings):
    for s in signs:
        if s["name"] != "give_way" or s.get("max_px", 0) < 26:
            continue
        tp = s["t_last"]
        sp = series.get("speed_index", [])
        ts = series.get("t", [])
        if not sp:
            continue
        before = [v for v, t in zip(sp, ts) if tp - 4.0 <= t <= tp - 1.2]
        at = [v for v, t in zip(sp, ts) if tp - 1.2 <= t <= tp + 0.8]
        if before and at and max(before) > 0 and \
                (sum(at) / len(at)) > 0.72 * (sum(before) / len(before)):
            findings.append(_f(
                "give_way_no_slowing", "major", tp,
                "Did not slow for a GIVE WAY sign",
                f"A GIVE WAY sign was passed at {tp:.1f}s with no measurable "
                f"reduction in speed.",
                "Approach a give-way line slowly enough to stop if anything "
                "is coming, and look both ways before joining.",
                element=SIGNS_ELEM, penalty=5,
                evidence={"t_last": tp, "max_px": s.get("max_px")}))


def rule_turn_prohibitions(signs, ego_events, findings):
    turns = [e for e in ego_events
             if e["event"] in ("left_turn", "right_turn", "u_turn",
                               "roundabout")]
    for s in signs:
        want = TURN_SIGN.get(s["name"])
        if not want:
            continue
        for e in turns:
            if not (0 <= e["t_start"] - s["t_last"] <= WINDOW_TURN):
                continue
            did = e["event"]
            if did == "roundabout":
                continue
            if did == want:
                findings.append(_f(
                    "prohibited_turn", "critical", e["t_start"],
                    f"Made a turn that was prohibited",
                    f"A {s['name'].replace('_', ' ')} sign was read at "
                    f"{s['t_last']:.1f}s and a {did.replace('_', ' ')} of "
                    f"{abs(e['degrees']):.0f} degrees followed at "
                    f"{e['t_start']:.1f}s.",
                    "Check the regulatory signs on the approach to a "
                    "junction before committing to a lane - a prohibited "
                    "turn is both a test failure and a head-on risk.",
                    element=SIGNS_ELEM, penalty=12, immediate=True,
                    evidence={"sign": s["name"], "sign_t": s["t_last"],
                              "turn": did, "turn_t": e["t_start"],
                              "degrees": e["degrees"]}))


def rule_mandatory(signs, ego_events, findings):
    turns = [e for e in ego_events
             if e["event"] in ("left_turn", "right_turn", "u_turn")]
    for s in signs:
        want = MANDATORY.get(s["name"])
        if not want or s.get("max_px", 0) < 24:
            continue
        after = [e for e in turns
                 if 0 <= e["t_start"] - s["t_last"] <= WINDOW_TURN]
        did = after[0]["event"] if after else "straight"
        if did == want:
            continue
        findings.append(_f(
            "mandatory_not_followed", "major", s["t_last"],
            "Did not follow a compulsory direction sign",
            f"A {s['name'].replace('_', ' ')} sign was read at "
            f"{s['t_last']:.1f}s but the vehicle went "
            f"{did.replace('_', ' ')}.",
            "A blue circular sign is an instruction, not advice. Where it "
            "shows a direction, that is the only permitted movement.",
            element=SIGNS_ELEM, penalty=6,
            evidence={"sign": s["name"], "sign_t": s["t_last"],
                      "did": did}))


def rule_no_entry(signs, series, moving_at, findings):
    for s in signs:
        if s["name"] not in ("no_entry", "wrong_way"):
            continue
        if s.get("max_px", 0) < 34:
            continue
        if not moving_at(s["t_last"]):
            continue
        findings.append(_f(
            "entered_no_entry", "critical", s["t_last"],
            "Drove towards a NO ENTRY sign",
            f"A {s['name'].replace('_', ' ')} sign grew to "
            f"{s.get('max_px')} px by {s['t_last']:.1f}s and the vehicle was "
            f"still moving forward.",
            "A no-entry sign faces you only when you are about to enter "
            "against the flow. Stop and turn around before the line.",
            element=SIGNS_ELEM, penalty=15, immediate=True,
            evidence={"sign": s["name"], "t_last": s["t_last"],
                      "max_px": s.get("max_px"), "conf": s.get("conf")}))


def rule_speed(signs, series, speed_kmh, findings, unjudged):
    """Posted limits. Judged only when a speed calibration exists."""
    limits = [s for s in signs
              if s["name"] == "speed_limit" and s.get("value")]
    if not limits:
        return
    if speed_kmh is None:
        for s in limits:
            unjudged.append({
                "rule": "overspeed", "t": s["t_last"],
                "text": f"A {s['value']} limit was read at {s['t_last']:.1f}s. "
                        f"Speed compliance was not judged: a single camera "
                        f"gives relative speed only. Supply one known speed "
                        f"to enable this check.",
                "evidence": {"value": s["value"], "t": s["t_last"]}})
        return
    ts = series.get("t", [])
    for i, s in enumerate(limits):
        t0 = s["t_last"]
        t1 = limits[i + 1]["t_last"] if i + 1 < len(limits) else (
            ts[-1] if ts else t0)
        seg = [(t, v) for t, v in zip(ts, speed_kmh) if t0 <= t <= t1]
        if not seg:
            continue
        over = [(t, v) for t, v in seg if v > s["value"] * 1.10]
        if len(over) >= 4:
            worst = max(over, key=lambda x: x[1])
            findings.append(_f(
                "overspeed", "major", worst[0],
                f"Exceeded a posted {s['value']} limit",
                f"Limit of {s['value']} read at {t0:.1f}s; estimated speed "
                f"reached {worst[1]:.0f} at {worst[0]:.1f}s.",
                "Adjust speed as soon as a new limit is posted, not when you "
                "reach the next hazard.",
                element=SPEED_ELEM, penalty=6,
                evidence={"limit": s["value"], "peak": worst[1],
                          "peak_t": worst[0], "n_samples": len(over),
                          "note": "speed is derived from a user-supplied "
                                  "calibration point, not measured"}))


def rule_lane(lane_rows, findings):
    """Lane events from the existing lane checker, if it was run."""
    table = {
        "wrong_side": ("Drove on the wrong side", 6, SIGNS_ELEM, "major",
                       "Keep to your own side of the centre line except when "
                       "overtaking, and return as soon as it is clear."),
        "lane_departure": ("Lane departure", 3, OBS_ELEM, "minor",
                           "Hold a steady line in the middle of the lane; "
                           "drifting is usually a sign of looking too close "
                           "to the bonnet."),
        "lane_change": ("Abrupt or unsignalled lane change", 2, OBS_ELEM,
                        "minor",
                        "Mirror, signal, then manoeuvre - and give the "
                        "indicator time to be seen before you move."),
    }
    for row in lane_rows or []:
        j = " ".join(str(c) for c in row).lower()
        for key, (title, pen, elem, sev, teach) in table.items():
            if key in j:
                t = 0.0
                for c in row:
                    try:
                        t = float(c)
                        break
                    except (TypeError, ValueError):
                        continue
                findings.append(_f(key, sev, t, title, j[:160], teach,
                                   element=elem, penalty=pen,
                                   evidence={"row": [str(c) for c in row]}))
                break


# ===================================================================== #
#  SCORING                                                              #
# ===================================================================== #
def judge(signs, heads, ego_events, series, lane_rows=None, speed_kmh=None,
          moving_at=None, video="drive"):
    findings, notes, unjudged = [], [], []
    if moving_at is None:
        def moving_at(t):
            return True

    rule_red_light(heads, series, moving_at, findings, notes)
    rule_stop_sign(signs, ego_events, series, findings, notes)
    rule_give_way(signs, ego_events, series, findings)
    rule_turn_prohibitions(signs, ego_events, findings)
    rule_mandatory(signs, ego_events, findings)
    rule_no_entry(signs, series, moving_at, findings)
    rule_speed(signs, series, speed_kmh, findings, unjudged)
    rule_lane(lane_rows, findings)
    findings.sort(key=lambda f: f["t"])
    findings = _dedupe(findings)

    pool = {n: mx for n, mx in ELEMENTS}
    lost = {n: 0 for n, _ in ELEMENTS}
    for f in findings:
        e = f.get("element")
        if e and f["penalty"]:
            lost[e] = min(pool[e], lost[e] + f["penalty"])
    marks = [(n, mx, mx - lost[n]) for n, mx in ELEMENTS]
    got = sum(m for _, _, m in marks)
    total = sum(mx for _, mx, _ in marks)
    pct = round(100.0 * got / total, 1) if total else 0.0
    immediate = [f for f in findings if f["immediate"]]
    passed = (pct >= PASS_MARK) and not immediate

    return {
        "video": video,
        "score": got, "max": total, "percent": pct, "passed": passed,
        "immediate_failures": [f["title"] + f" at {f['t']:.1f}s"
                               for f in immediate],
        "findings": findings,
        "good": notes,
        "not_judged": unjudged,
        "elements": [{"name": n, "max": mx, "marks": m} for n, mx, m in marks],
        "counts": {
            "critical": sum(1 for f in findings if f["severity"] == "critical"),
            "major": sum(1 for f in findings if f["severity"] == "major"),
            "minor": sum(1 for f in findings if f["severity"] == "minor"),
            "advisory": sum(1 for f in findings if f["severity"] == "advisory"),
        },
    }


def write_rto_csv(report, path="practical_result.csv"):
    """Same three columns the existing RTO module imports (option 14)."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["element", "max", "marks"])
        for e in report["elements"]:
            w.writerow([e["name"], e["max"], e["marks"]])
    return path


# ===================================================================== #
#  SELF TEST - no video, no model                                       #
# ===================================================================== #
def selftest():
    series = {"t": [0, 1, 2, 3, 4, 5, 6, 7, 8],
              "speed_index": [.3, .3, .3, .3, .3, .3, .3, .3, .3]}

    def moving(t):
        return True

    r = judge([], [], [], series, moving_at=moving)
    assert r["score"] == 100 and r["passed"], r
    print("  clean drive                  -> 100/100 PASS")

    heads = [{"id": 1, "t_start": 1.0, "t_end": 5.2, "frames": 20,
              "max_area_frac": 0.004, "last_bbox": [0, 0, 10, 30],
              "exit_edges": ["top"],
              "spans": [{"state": "red", "t_start": 2.0, "t_end": 5.0}],
              "detail": []}]
    r = judge([], heads, [], series, moving_at=moving)
    assert not r["passed"] and r["immediate_failures"], r
    assert r["findings"][0]["rule"] == "red_light_run"
    print("  red light, car moving        -> IMMEDIATE FAIL")

    r = judge([], heads, [], series, moving_at=lambda t: t < 2.5)
    assert r["passed"] and r["good"], r
    print("  red light, car stopped       -> PASS, credited as a good stop")

    # the same head, but it was LOST mid-frame instead of driven under.
    # This is the regression test for the bug that produced two false
    # red-light accusations on a clean test drive.
    lost = [dict(heads[0], exit_edges=[])]
    r = judge([], lost, [], series, moving_at=moving)
    assert not any(f["rule"] == "red_light_run" for f in r["findings"]), r
    print("  red light, tracker lost it   -> no accusation (dropout, not a pass)")

    # one physical head reported as several fragments must be charged once
    frag = [dict(heads[0], id=i, t_start=1.0 + i, t_end=5.2 + i,
                 spans=[{"state": "red", "t_start": 2.0 + i,
                         "t_end": 5.0 + i}]) for i in range(3)]
    r = judge([], frag, [], series, moving_at=moving)
    assert sum(1 for f in r["findings"]
               if f["rule"] == "red_light_run") == 1, r["findings"]
    print("  one light, three fragments   -> charged once, not three times")

    signs = [{"name": "stop", "t_first": 1.0, "t_last": 4.0, "max_px": 70,
              "conf": 0.9}]
    r = judge(signs, [], [], series, moving_at=moving)
    assert any(f["rule"] == "stop_sign_not_stopped" for f in r["findings"])
    r2 = judge(signs, [], [{"event": "stopped", "t_start": 3.6, "t_end": 4.4}],
               series, moving_at=moving)
    assert not any(f["rule"] == "stop_sign_not_stopped" for f in r2["findings"])
    print("  STOP sign, no halt / halt    -> fault / no fault")

    # The sign leaves the frame seconds before the line is reached, so a
    # stop AFTER the track ends is the correct response, not a missed one.
    r3 = judge(signs, [], [{"event": "stopped", "t_start": 9.0,
                            "t_end": 12.0}], series, moving_at=moving)
    assert not any(f["rule"] == "stop_sign_not_stopped" for f in r3["findings"])
    print("  STOP sign, halt 5s later     -> no fault (sign leaves frame first)")

    signs = [{"name": "no_left_turn", "t_first": 1.0, "t_last": 2.0,
              "max_px": 60, "conf": .9}]
    ev = [{"event": "left_turn", "t_start": 4.0, "t_end": 6.0, "degrees": 88.0,
           "side": "left"}]
    r = judge(signs, [], ev, series, moving_at=moving)
    assert any(f["rule"] == "prohibited_turn" for f in r["findings"])
    ev2 = [{"event": "right_turn", "t_start": 4.0, "t_end": 6.0,
            "degrees": -88.0, "side": "right"}]
    r2 = judge(signs, [], ev2, series, moving_at=moving)
    assert not any(f["rule"] == "prohibited_turn" for f in r2["findings"])
    print("  no-left-turn + left / right  -> fault / no fault")

    signs = [{"name": "speed_limit", "t_first": 1.0, "t_last": 2.0,
              "max_px": 60, "conf": .9, "value": 40}]
    r = judge(signs, [], [], series, moving_at=moving)
    assert r["not_judged"] and not r["findings"], r
    print("  limit, no calibration        -> reported as NOT JUDGED, no guess")
    r = judge(signs, [], [], series, speed_kmh=[20, 25, 60, 61, 62, 63, 30,
                                                20, 20], moving_at=moving)
    assert any(f["rule"] == "overspeed" for f in r["findings"])
    print("  limit, with calibration      -> overspeed found")

    p = write_rto_csv(r, "/tmp/_pr.csv")
    rows = list(csv.reader(open(p)))
    assert rows[0] == ["element", "max", "marks"] and len(rows) == 9
    os.remove(p)
    print("  practical_result.csv         -> 8 elements, RTO import intact")
    print("\nSELFTEST PASSED")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv or len(sys.argv) == 1:
        selftest()
