"""
taxonomy - one vocabulary for signs from anywhere, and an honest UNKNOWN.

This project's 72 sign classes follow Indian practice (IRC/MoRTH). A
German Vorfahrt sign, an American octagonal STOP with English text and a
Chinese circular speed limit all mean things the existing class list can
mostly express - but the class NAMES are local, and forcing a foreign
sign into the nearest Indian name loses information and is often simply
wrong.

So there are two layers:

  **meaning**  what the sign tells a driver to do. Shared worldwide.
               A speed limit is a speed limit in Mumbai, Munich and
               Michigan.
  **variant**  the regional design that carried that meaning. Kept,
               because "stop" rendered as a red octagon and "stop"
               rendered as a red disc with a hand are not interchangeable
               to a detector, and because a user asking "what sign was
               that" wants the local answer.

The third piece is the one most sign systems get wrong: **UNKNOWN is a
first-class answer.** A classifier trained on 72 Indian classes shown a
Chinese height-restriction sign it has never seen should say so, not pick
the nearest Indian class with 0.3 confidence. nv/infer.py already has an
open-set novelty gate; this module gives the result somewhere honest to
land.

    python -m nv.taxonomy            run the checks
    python -m nv.taxonomy coverage   what maps where
"""
from __future__ import annotations

import sys

# ---- the shared meanings ------------------------------------------- #
SPEED_LIMIT = "speed_limit"
SPEED_LIMIT_END = "speed_limit_end"
STOP = "stop"
GIVE_WAY = "give_way"
NO_ENTRY = "no_entry"
PRIORITY = "priority"
WARNING = "warning"
MANDATORY_DIRECTION = "mandatory_direction"
NO_OVERTAKING = "no_overtaking"
PEDESTRIAN_CROSSING = "pedestrian_crossing"
SCHOOL_ZONE = "school_zone"
ROAD_WORK = "road_work"
RAILWAY = "railway"
PROHIBITION = "prohibition"          # other "you may not"
RESTRICTION = "restriction"          # physical limits: height, weight, width
INFORMATION = "information"          # hospital, fuel, parking
UNKNOWN = "unknown"

MEANINGS = [SPEED_LIMIT, SPEED_LIMIT_END, STOP, GIVE_WAY, NO_ENTRY,
            PRIORITY, WARNING, MANDATORY_DIRECTION, NO_OVERTAKING,
            PEDESTRIAN_CROSSING, SCHOOL_ZONE, ROAD_WORK, RAILWAY,
            PROHIBITION, RESTRICTION, INFORMATION, UNKNOWN]

# How urgent each meaning is for a driver. Used to decide what to surface
# when several signs are visible, not to decide what a sign IS.
PRIORITY_ORDER = {
    STOP: 10, NO_ENTRY: 10, GIVE_WAY: 9, RAILWAY: 9, SPEED_LIMIT: 8,
    PEDESTRIAN_CROSSING: 8, SCHOOL_ZONE: 8, ROAD_WORK: 7, NO_OVERTAKING: 6,
    MANDATORY_DIRECTION: 6, PROHIBITION: 5, RESTRICTION: 5, PRIORITY: 4,
    SPEED_LIMIT_END: 3, WARNING: 3, INFORMATION: 1, UNKNOWN: 2,
}

# ---- this project's 72 Indian classes -> meaning -------------------- #
IN_MAP = {
    "speed_limit": SPEED_LIMIT, "end_speed_limit": SPEED_LIMIT_END,
    "stop": STOP, "stop_ahead": WARNING, "give_way": GIVE_WAY,
    "no_entry": NO_ENTRY, "wrong_way": NO_ENTRY, "one_way": MANDATORY_DIRECTION,
    "priority_road": PRIORITY,
    "no_overtaking": NO_OVERTAKING,
    "pedestrian_crossing": PEDESTRIAN_CROSSING,
    "pedestrian_only": MANDATORY_DIRECTION,
    "pedestrian_subway": INFORMATION, "no_pedestrians": PROHIBITION,
    "school_ahead": SCHOOL_ZONE,
    "men_at_work": ROAD_WORK, "barrier_ahead": ROAD_WORK,
    "railway_gated": RAILWAY, "railway_ungated": RAILWAY,
    "crossbuck": RAILWAY,
    "ahead_only": MANDATORY_DIRECTION, "ahead_or_left": MANDATORY_DIRECTION,
    "ahead_or_right": MANDATORY_DIRECTION, "keep_left": MANDATORY_DIRECTION,
    "keep_right": MANDATORY_DIRECTION, "turn_left_ahead": MANDATORY_DIRECTION,
    "turn_right_ahead": MANDATORY_DIRECTION,
    "roundabout_mandatory": MANDATORY_DIRECTION,
    "no_left_turn": PROHIBITION, "no_right_turn": PROHIBITION,
    "no_u_turn": PROHIBITION, "no_parking": PROHIBITION,
    "no_stopping": PROHIBITION, "no_horn": PROHIBITION,
    "no_cycles": PROHIBITION, "no_trucks": PROHIBITION,
    "height_limit": RESTRICTION, "weight_limit": RESTRICTION,
    "width_limit": RESTRICTION,
    "hospital": INFORMATION, "first_aid": INFORMATION,
    "fuel_station": INFORMATION, "parking": INFORMATION,
    "bus_stop": INFORMATION,
    "cycle_crossing": WARNING, "cycle_track": MANDATORY_DIRECTION,
    "cattle": WARNING, "falling_rocks": WARNING, "slippery_road": WARNING,
    "loose_gravel": WARNING, "rough_road": WARNING, "speed_breaker": WARNING,
    "dangerous_dip": WARNING, "narrow_bridge": WARNING,
    "narrow_road": WARNING, "gap_in_median": WARNING,
    "curve_left": WARNING, "curve_right": WARNING, "double_bend": WARNING,
    "hairpin_left": WARNING, "hairpin_right": WARNING,
    "steep_ascent": WARNING, "steep_descent": WARNING,
    "cross_road": WARNING, "side_road_left": WARNING,
    "side_road_right": WARNING, "t_junction": WARNING,
    "y_junction": WARNING, "merge_ahead": WARNING,
    "roundabout_ahead": WARNING, "two_way_traffic": WARNING,
    "traffic_signal_ahead": WARNING,
}

# ---- GTSRB's 43 German classes -> the same meanings ----------------- #
# Indices are GTSRB's own. Several have no Indian equivalent at all,
# which is the point: they map to a MEANING without pretending to be an
# Indian class.
GTSRB_MAP = {
    0: (SPEED_LIMIT, "DE speed limit 20"), 1: (SPEED_LIMIT, "DE 30"),
    2: (SPEED_LIMIT, "DE 50"), 3: (SPEED_LIMIT, "DE 60"),
    4: (SPEED_LIMIT, "DE 70"), 5: (SPEED_LIMIT, "DE 80"),
    6: (SPEED_LIMIT_END, "DE end of 80"), 7: (SPEED_LIMIT, "DE 100"),
    8: (SPEED_LIMIT, "DE 120"),
    9: (NO_OVERTAKING, "DE no overtaking"),
    10: (NO_OVERTAKING, "DE no overtaking by trucks"),
    11: (PRIORITY, "DE priority at next intersection"),
    12: (PRIORITY, "DE priority road"),
    13: (GIVE_WAY, "DE yield"), 14: (STOP, "DE stop"),
    15: (PROHIBITION, "DE no vehicles"),
    16: (PROHIBITION, "DE no trucks"), 17: (NO_ENTRY, "DE no entry"),
    18: (WARNING, "DE general caution"),
    19: (WARNING, "DE dangerous curve left"),
    20: (WARNING, "DE dangerous curve right"),
    21: (WARNING, "DE double curve"), 22: (WARNING, "DE bumpy road"),
    23: (WARNING, "DE slippery road"), 24: (WARNING, "DE road narrows"),
    25: (ROAD_WORK, "DE road work"),
    26: (WARNING, "DE traffic signals"),
    27: (PEDESTRIAN_CROSSING, "DE pedestrians"),
    28: (SCHOOL_ZONE, "DE children crossing"),
    29: (WARNING, "DE bicycles crossing"),
    30: (WARNING, "DE beware of ice/snow"),
    31: (WARNING, "DE wild animals crossing"),
    32: (SPEED_LIMIT_END, "DE end of all restrictions"),
    33: (MANDATORY_DIRECTION, "DE turn right ahead"),
    34: (MANDATORY_DIRECTION, "DE turn left ahead"),
    35: (MANDATORY_DIRECTION, "DE ahead only"),
    36: (MANDATORY_DIRECTION, "DE go straight or right"),
    37: (MANDATORY_DIRECTION, "DE go straight or left"),
    38: (MANDATORY_DIRECTION, "DE keep right"),
    39: (MANDATORY_DIRECTION, "DE keep left"),
    40: (MANDATORY_DIRECTION, "DE roundabout mandatory"),
    41: (SPEED_LIMIT_END, "DE end of no overtaking"),
    42: (SPEED_LIMIT_END, "DE end of no overtaking by trucks"),
}

# Regional designs that carry a meaning. Used to describe, not to detect.
VARIANTS = {
    STOP: {"IN": "red octagon, STOP", "DE": "red octagon, STOP",
           "US": "red octagon, STOP", "JP": "red inverted triangle, 止まれ"},
    GIVE_WAY: {"IN": "inverted triangle, GIVE WAY",
               "DE": "inverted triangle, blank",
               "US": "inverted triangle, YIELD"},
    SPEED_LIMIT: {"IN": "white disc, red ring, black number",
                  "DE": "white disc, red ring, black number",
                  "US": "white rectangle, SPEED LIMIT above number"},
    NO_ENTRY: {"IN": "red disc, white horizontal bar",
               "DE": "red disc, white horizontal bar",
               "US": "white rectangle, DO NOT ENTER"},
    PEDESTRIAN_CROSSING: {"IN": "blue square or triangle, walking figure",
                          "DE": "blue square, walking figure on crossing",
                          "US": "fluorescent yellow-green diamond"},
}

REGIONS = ("IN", "DE", "EU", "US", "CN", "JP", "unknown")


def meaning_of(label, source="IN"):
    """Project or GTSRB label -> (meaning, variant description).

    Anything unrecognised returns UNKNOWN rather than a guess. That is
    the whole point of this function."""
    if label is None:
        return UNKNOWN, "no label"
    if source == "GTSRB":
        try:
            m, v = GTSRB_MAP[int(label)]
            return m, v
        except (KeyError, ValueError, TypeError):
            return UNKNOWN, f"GTSRB class {label} not mapped"
    s = str(label)
    if s in IN_MAP:
        return IN_MAP[s], VARIANTS.get(IN_MAP[s], {}).get("IN", s)
    if s.startswith("speed_limit"):
        return SPEED_LIMIT, s
    if s.startswith("nx_") or s in ("unidentified", "unknown", "background"):
        return UNKNOWN, "rejected by the open-set gate"
    return UNKNOWN, f"'{s}' is not in any taxonomy"


def describe(label, source="IN", region=None):
    """A structured answer suitable for the scene representation."""
    m, v = meaning_of(label, source)
    out = {"meaning": m, "label": str(label), "source_taxonomy": source,
           "variant": v, "urgency": PRIORITY_ORDER.get(m, 0),
           "is_known": m != UNKNOWN}
    if region and m in VARIANTS and region in VARIANTS[m]:
        out["regional_design"] = VARIANTS[m][region]
    if m == UNKNOWN:
        out["note"] = ("not forced into a known class; the classifier "
                       "did not recognise this sign")
    return out


def most_urgent(labels, source="IN"):
    """Which of several visible signs a driver most needs. Never invents:
    an all-unknown list returns UNKNOWN."""
    if not labels:
        return None
    best, bl = None, None
    for l in labels:
        m, _ = meaning_of(l, source)
        if best is None or PRIORITY_ORDER.get(m, 0) > PRIORITY_ORDER.get(best, 0):
            best, bl = m, l
    return {"meaning": best, "label": bl,
            "urgency": PRIORITY_ORDER.get(best, 0)}


# ===================================================================== #
#  OBJECTS - one vocabulary across COCO, ADE20K and this project         #
# ===================================================================== #
# Part 9's requirement is a single vocabulary, with SOURCE LABELS KEPT so
# a bad mapping can be diagnosed rather than silently absorbed. Hence
# every result below carries `source` and `source_label` alongside the
# unified answer.
OBJ_VEHICLE = "vehicle"
OBJ_PERSON = "person"
OBJ_CYCLIST = "cyclist"
OBJ_ANIMAL = "animal"
OBJ_OBSTACLE = "obstacle"
OBJ_SIGN = "sign"
OBJ_LIGHT = "traffic_light"
OBJ_ROAD = "road_surface"
OBJ_SIDEWALK = "sidewalk"
OBJ_STRUCTURE = "structure"
OBJ_VEGETATION = "vegetation"
OBJ_SKY = "sky"
OBJ_UNKNOWN = "unknown"

OBJECT_CLASSES = [OBJ_VEHICLE, OBJ_PERSON, OBJ_CYCLIST, OBJ_ANIMAL,
                  OBJ_OBSTACLE, OBJ_SIGN, OBJ_LIGHT, OBJ_ROAD,
                  OBJ_SIDEWALK, OBJ_STRUCTURE, OBJ_VEGETATION, OBJ_SKY,
                  OBJ_UNKNOWN]

# COCO, as YOLO emits it. Sub-type is kept because "truck" and "car" are
# both vehicles and the difference matters to a driver.
COCO_MAP = {
    "person": (OBJ_PERSON, None), "bicycle": (OBJ_CYCLIST, "bicycle"),
    "car": (OBJ_VEHICLE, "car"), "motorcycle": (OBJ_VEHICLE, "motorcycle"),
    "bus": (OBJ_VEHICLE, "bus"), "truck": (OBJ_VEHICLE, "truck"),
    "train": (OBJ_VEHICLE, "train"), "boat": (OBJ_UNKNOWN, "boat"),
    "traffic light": (OBJ_LIGHT, None), "stop sign": (OBJ_SIGN, "stop"),
    "fire hydrant": (OBJ_OBSTACLE, "hydrant"),
    "parking meter": (OBJ_OBSTACLE, "parking meter"),
    "bench": (OBJ_OBSTACLE, "bench"), "chair": (OBJ_OBSTACLE, "chair"),
    "bird": (OBJ_ANIMAL, "bird"), "cat": (OBJ_ANIMAL, "cat"),
    "dog": (OBJ_ANIMAL, "dog"), "horse": (OBJ_ANIMAL, "horse"),
    "sheep": (OBJ_ANIMAL, "sheep"), "cow": (OBJ_ANIMAL, "cow"),
    "elephant": (OBJ_ANIMAL, "elephant"), "bear": (OBJ_ANIMAL, "bear"),
    "zebra": (OBJ_ANIMAL, "zebra"), "giraffe": (OBJ_ANIMAL, "giraffe"),
}

# ADE20K group names as nv/semantic.py emits them.
ADE_GROUP_MAP = {
    "drivable": OBJ_ROAD, "sidewalk": OBJ_SIDEWALK,
    "vehicle": OBJ_VEHICLE, "person": OBJ_PERSON,
    "building": OBJ_STRUCTURE, "boundary": OBJ_STRUCTURE,
    "vegetation": OBJ_VEGETATION, "sky": OBJ_SKY,
    "sign_or_light": OBJ_SIGN, "ground_other": OBJ_ROAD,
    "other": OBJ_UNKNOWN,
}

# This project's own schema kinds.
KIND_MAP = {"vehicle": OBJ_VEHICLE, "person": OBJ_PERSON,
            "sign": OBJ_SIGN, "light": OBJ_LIGHT,
            "obstacle": OBJ_OBSTACLE, "animal": OBJ_ANIMAL,
            "area": OBJ_ROAD, "lane": OBJ_ROAD, "scalar": OBJ_UNKNOWN}


def unify(label, source, conf=None, kind=None):
    """Any detector's label -> the shared object vocabulary.

    `source` is "coco", "ade", "neovision" or "gtsrb". The source label
    and confidence are always returned unchanged, because the point of a
    shared vocabulary is to compare models, and you cannot debug a
    mis-mapping you have thrown away."""
    out = {"source": source, "source_label": label, "confidence": conf,
           "class": OBJ_UNKNOWN, "sub_type": None, "is_known": False}
    if source == "coco":
        hit = COCO_MAP.get(str(label))
        if hit:
            out["class"], out["sub_type"] = hit
    elif source == "ade":
        c = ADE_GROUP_MAP.get(str(label))
        if c:
            out["class"] = c
    elif source == "gtsrb":
        m, v = meaning_of(label, "GTSRB")
        out["class"] = OBJ_SIGN if m != UNKNOWN else OBJ_UNKNOWN
        out["sub_type"] = m if m != UNKNOWN else None
        out["variant"] = v
    elif source == "neovision":
        if kind and kind in KIND_MAP:
            out["class"] = KIND_MAP[kind]
        m, _ = meaning_of(label, "IN")
        if m != UNKNOWN:
            out["class"] = OBJ_SIGN
            out["sub_type"] = m
    out["is_known"] = out["class"] != OBJ_UNKNOWN
    if not out["is_known"]:
        out["note"] = (f"'{label}' from {source} has no mapping; kept as "
                       f"unknown rather than forced into a near class")
    return out


def coverage():
    import nv.signgen as SG
    unmapped = [c for c in SG.CLASSES if c not in IN_MAP]
    counts = {}
    for c in SG.CLASSES:
        m = IN_MAP.get(c, UNKNOWN)
        counts[m] = counts.get(m, 0) + 1
    print(f"project classes: {len(SG.CLASSES)}, mapped: "
          f"{len(SG.CLASSES) - len(unmapped)}")
    if unmapped:
        print(f"  UNMAPPED ({len(unmapped)}): {', '.join(sorted(unmapped))}")
    print("\nby meaning:")
    for m in sorted(counts, key=lambda x: -counts[x]):
        print(f"  {m:22s} {counts[m]:3d}")
    gm = {}
    for i, (m, _) in GTSRB_MAP.items():
        gm[m] = gm.get(m, 0) + 1
    print(f"\nGTSRB: {len(GTSRB_MAP)}/43 German classes mapped")
    for m in sorted(gm, key=lambda x: -gm[x]):
        print(f"  {m:22s} {gm[m]:3d}")
    shared = set(counts) & set(gm)
    print(f"\nmeanings reachable from BOTH taxonomies: {len(shared)}")
    print(f"  {', '.join(sorted(shared))}")
    return unmapped


def selftest():
    import nv.signgen as SG
    ok = []
    unmapped = [c for c in SG.CLASSES if c not in IN_MAP]
    ok.append((f"all {len(SG.CLASSES)} project classes map to a meaning "
               f"({len(unmapped)} unmapped)", not unmapped))
    ok.append(("every mapped meaning is in the vocabulary",
               all(v in MEANINGS for v in IN_MAP.values())))
    ok.append((f"all 43 GTSRB classes mapped ({len(GTSRB_MAP)})",
               len(GTSRB_MAP) == 43))
    ok.append(("GTSRB meanings are in the same vocabulary",
               all(m in MEANINGS for m, _ in GTSRB_MAP.values())))

    # the cross-taxonomy point: same meaning, different local name
    a, _ = meaning_of("stop", "IN")
    b, _ = meaning_of(14, "GTSRB")
    ok.append((f"an Indian STOP and a German STOP share a meaning "
               f"({a} == {b})", a == b == STOP))
    a, _ = meaning_of("give_way", "IN")
    b, _ = meaning_of(13, "GTSRB")
    ok.append((f"give_way and DE yield share a meaning ({a} == {b})",
               a == b == GIVE_WAY))

    # the honesty point
    m, note = meaning_of("chinese_height_restriction", "IN")
    ok.append((f"an unseen foreign sign returns UNKNOWN, not a guess "
               f"({m})", m == UNKNOWN))
    ok.append(("an open-set rejection returns UNKNOWN",
               meaning_of("unidentified")[0] == UNKNOWN))
    ok.append(("a negative class returns UNKNOWN",
               meaning_of("nx_billboard")[0] == UNKNOWN))
    ok.append(("an unmapped GTSRB index returns UNKNOWN",
               meaning_of(99, "GTSRB")[0] == UNKNOWN))

    d = describe("stop", region="US")
    ok.append((f"describe keeps the regional design "
               f"({d.get('regional_design','-')})",
               d["meaning"] == STOP and "octagon" in d["regional_design"]))
    d2 = describe("some_new_sign")
    ok.append(("an unknown sign is flagged is_known=False with a note",
               d2["is_known"] is False and "note" in d2))

    u = most_urgent(["parking", "stop", "curve_left"])
    ok.append((f"stop outranks parking and a curve warning "
               f"(picked {u['label']})", u["meaning"] == STOP))
    u2 = most_urgent(["nx_billboard", "mystery"])
    ok.append((f"an all-unknown list stays UNKNOWN ({u2['meaning']})",
               u2["meaning"] == UNKNOWN))

    # ---- the object vocabulary across four sources
    import nv.detect as DET
    import nv.semantic as SEM
    cocos = [c for c in DET.ROAD_CLASSES]
    unmapped_coco = [c for c in cocos if c not in COCO_MAP]
    ok.append((f"every road-relevant COCO class maps "
               f"({len(unmapped_coco)} unmapped)", not unmapped_coco))
    unmapped_ade = [g for g in SEM.GROUPS if g not in ADE_GROUP_MAP]
    ok.append((f"every ADE group maps ({len(unmapped_ade)} unmapped)",
               not unmapped_ade))
    ok.append(("COCO car and ADE vehicle land on the same class",
               unify("car", "coco")["class"]
               == unify("vehicle", "ade")["class"] == OBJ_VEHICLE))
    ok.append(("COCO truck keeps its sub-type for a driver",
               unify("truck", "coco")["sub_type"] == "truck"))
    ok.append(("a bicycle is a cyclist, not a plain vehicle",
               unify("bicycle", "coco")["class"] == OBJ_CYCLIST))
    r = unify("aeroplane", "coco", conf=0.9)
    ok.append((f"an off-domain COCO class stays unknown with a note "
               f"({r['class']})",
               r["class"] == OBJ_UNKNOWN and "note" in r))
    ok.append(("the source label and confidence survive the mapping",
               r["source_label"] == "aeroplane" and r["confidence"] == 0.9))
    g = unify(14, "gtsrb", conf=0.8)
    ok.append((f"a GTSRB stop becomes a sign with meaning kept "
               f"({g['sub_type']})",
               g["class"] == OBJ_SIGN and g["sub_type"] == STOP))
    n = unify("give_way", "neovision", kind="sign")
    ok.append((f"a project sign keeps its meaning ({n['sub_type']})",
               n["class"] == OBJ_SIGN and n["sub_type"] == GIVE_WAY))

    for msg, good in ok:
        print(f"   [{'ok' if good else 'FAIL'}] {msg}")
    n = sum(1 for _, g in ok if g)
    print(f"{n}/{len(ok)} taxonomy checks passed")
    return n == len(ok)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "coverage":
        coverage()
    else:
        raise SystemExit(0 if selftest() else 1)
