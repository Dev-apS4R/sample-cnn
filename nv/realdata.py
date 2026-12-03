"""
realdata - the real and game-engine imagery, indexed and cached.

Four sources, each answering a different weakness:

  IDD      7,937 photographs of Indian roads with sign boxes (the India
           Driving Dataset detection subset). This is the one that matters.
           It supplies real BACKGROUNDS to paste synthetic signs onto, real
           NEGATIVES that the proposal stage actually returns on a real
           road, real SIGN CROPS for the is-this-a-sign head, and the boxes
           the learned detector is trained on.
  CARLA    1,028 frames rendered by a game engine, with traffic-light and
           vehicle boxes. Unreal Engine is what GTA V and BeamNG also are,
           near enough: flat ambient light, clean edges, no sensor noise,
           LOD popping. Training on photographs alone leaves a model that
           is wrong in exactly that direction.
  Seawoods the 14 sign textures out of the project's own BeamNG map. These
           are not "like" what that drive shows - they ARE what it shows,
           so the map's own signs become labelled training data.
  misc     a few hundred more Indian road frames for background variety.

Everything is cached as JPEG bytes inside one .npz rather than as loose
files or raw arrays: a raw 192x192 tile is 110 kB and there are tens of
thousands of them, which does not fit in memory, while the JPEG is about
8 kB and decodes in half a millisecond - far less than the augmentation
that follows it.

    python -m nv.realdata prep        build the caches (~15 min)
    python -m nv.realdata check
"""
import glob
import io
import os
import random
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "data")
EXT = os.environ.get("NV_EXT", "/home/claude/ext")
BEAMNG = os.environ.get(
    "NV_BEAMNG",
    "/home/claude/neodrive_src/NeoDriveSim_Project/02_BeamNG_Mod/"
    "levels/seawoods/art/signs")

IDD = os.path.join(EXT, "abhay")
CARLA = os.path.join(EXT, "carla")
SHEH = os.path.join(EXT, "shehsaath")
DCL = os.path.join(EXT, "datacluster")

# What the BeamNG map's own textures mean, in this project's vocabulary.
SEAWOODS_MAP = {
    "give_way": ("give_way", None), "no_entry": ("no_entry", None),
    "no_overtaking": ("no_overtaking", None),
    "no_parking": ("no_parking", None),
    "pedestrian_crossing": ("pedestrian_crossing", None),
    "roundabout": ("roundabout_ahead", None),
    "school_ahead": ("school_ahead", None),
    "speed_30": ("speed_limit", 30), "speed_40": ("speed_limit", 40),
    "speed_50": ("speed_limit", 50),
    "speed_hump": ("speed_breaker", None), "stop": ("stop", None),
    "turn_left": ("turn_left_ahead", None),
    "turn_right": ("turn_right_ahead", None),
}


# ===================================================================== #
#  INDEXING                                                             #
# ===================================================================== #
def idd_pairs():
    """-> [(image_path, [(x,y,w,h), ...])]. Boxes are class-agnostic: the
    dataset labels 'a traffic sign is here' and nothing more, which is
    exactly what a detector needs and nothing a classifier can use."""
    out = []
    for lp in sorted(glob.glob(os.path.join(IDD, "labels", "*", "*", "*.txt"))):
        rel = os.path.relpath(lp, os.path.join(IDD, "labels"))[:-4]
        ip = os.path.join(IDD, "JPEGImages", rel + ".jpg")
        if os.path.exists(ip):
            out.append((ip, lp))
    return out


def read_yolo(lp, W, H):
    boxes = []
    try:
        for ln in open(lp):
            p = ln.split()
            if len(p) < 5:
                continue
            cx, cy, w, h = [float(v) for v in p[1:5]]
            x0 = int((cx - w / 2) * W); y0 = int((cy - h / 2) * H)
            boxes.append((max(0, x0), max(0, y0),
                          max(1, int(w * W)), max(1, int(h * H))))
    except OSError:
        pass
    return boxes


def carla_pairs():
    """-> [(image_path, [(name, box)])] from the Pascal-VOC annotations."""
    out = []
    # The Pascal-VOC files live under labels/<split>/, and the <filename>
    # field inside them is not reliable - the image is found by stem within
    # the same split instead.
    for xp in sorted(glob.glob(os.path.join(CARLA, "labels", "*", "*.xml"))):
        try:
            r = ET.parse(xp).getroot()
        except ET.ParseError:
            continue
        split = os.path.basename(os.path.dirname(xp))
        stem = os.path.splitext(os.path.basename(xp))[0]
        img = None
        for ext in (".png", ".jpg", ".jpeg"):
            c = os.path.join(CARLA, "images", split, stem + ext)
            if os.path.exists(c):
                img = c
                break
        if img is None:
            continue
        objs = []
        for o in r.findall("object"):
            nm = (o.findtext("name") or "").strip()
            bb = o.find("bndbox")
            if bb is None:
                continue
            x1 = int(float(bb.findtext("xmin"))); y1 = int(float(bb.findtext("ymin")))
            x2 = int(float(bb.findtext("xmax"))); y2 = int(float(bb.findtext("ymax")))
            objs.append((nm, (x1, y1, max(1, x2 - x1), max(1, y2 - y1))))
        out.append((img, objs))
    return out


def misc_images():
    out = []
    out += sorted(glob.glob(os.path.join(SHEH, "Indian_dataset", "images",
                                         "*", "*.jpg")))
    out += sorted(glob.glob(os.path.join(DCL, "sample_datasets", "*", "*.jpg")))
    return out


def seawoods_faces():
    """-> [(class_name, value, rgba)] from the project's own BeamNG map."""
    out = []
    for p in sorted(glob.glob(os.path.join(BEAMNG, "*.png"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem not in SEAWOODS_MAP:
            continue
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        if im.shape[2] == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
        cls, val = SEAWOODS_MAP[stem]
        out.append((cls, val, im))
    return out


# ===================================================================== #
#  CACHE BUILD                                                          #
# ===================================================================== #
def _enc(img, q=88):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return buf.tobytes() if ok else b""


def _overlaps(box, boxes, pad=0.25):
    x, y, w, h = box
    for bx, by, bw, bh in boxes:
        px, py = pad * bw, pad * bh
        if (x < bx + bw + px and x + w > bx - px and
                y < by + bh + py and y + h > by - py):
            return True
    return False


def build(n_bg=14000, n_sign=9000, n_neg=14000, tile=192, crop=96, seed=0,
          verbose=True):
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    idd = idd_pairs()
    car = carla_pairs()
    msc = misc_images()
    if verbose:
        print(f"IDD {len(idd)} labelled frames | CARLA {len(car)} | "
              f"misc {len(msc)}")
    if not idd and not car:
        print("no real imagery found - set NV_EXT to the folder holding the "
              "cloned datasets")
        return

    bg, sg, ng, lt = [], [], [], []
    bg_src, ng_src = [], []
    frames = [(p, lp, "idd") for p, lp in idd] + \
             [(p, None, "carla") for p, _ in car] + \
             [(p, None, "misc") for p in msc]
    rng.shuffle(frames)
    carla_boxes = {p: o for p, o in car}

    per_bg = max(1, n_bg // max(1, len(frames)) + 1)
    per_ng = max(1, n_neg // max(1, len(frames)) + 1)
    done = 0
    for ip, lp, kind in frames:
        if len(bg) >= n_bg and len(ng) >= n_neg and len(sg) >= n_sign:
            break
        im = cv2.imread(ip)
        if im is None:
            continue
        H, W = im.shape[:2]
        done += 1
        if kind == "idd":
            boxes = read_yolo(lp, W, H)
        elif kind == "carla":
            boxes = [b for nm, b in carla_boxes.get(ip, [])
                     if nm in ("traffic_sign", "traffic_light")]
            for nm, b in carla_boxes.get(ip, []):
                if nm == "traffic_light" and len(lt) < 6000:
                    x, y, w, h = b
                    if min(w, h) >= 6:
                        p = int(0.35 * max(w, h))
                        c = im[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
                        if c.size:
                            lt.append(_enc(cv2.resize(c, (crop, crop),
                                                      interpolation=cv2.INTER_AREA)))
        else:
            boxes = []

        # real sign crops - framed the way the proposal stage frames them
        if len(sg) < n_sign:
            for b in boxes[:3]:
                if kind == "carla":
                    continue
                x, y, w, h = b
                if min(w, h) < 10:
                    continue
                p = int((0.10 + 0.22 * nprng.random()) * max(w, h))
                c = im[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
                if c.size:
                    sg.append(_enc(cv2.resize(c, (crop, crop),
                                              interpolation=cv2.INTER_AREA)))

        # background tiles, avoiding every labelled sign
        for _ in range(per_bg):
            if len(bg) >= n_bg:
                break
            s = int(nprng.integers(tile, max(tile + 1, min(H, W) // 2)))
            x = int(nprng.integers(0, max(1, W - s)))
            y = int(nprng.integers(0, max(1, int(H * 0.86) - s)))
            if _overlaps((x, y, s, s), boxes):
                continue
            t = im[y:y + s, x:x + s]
            if t.size == 0:
                continue
            bg.append(_enc(cv2.resize(t, (tile, tile),
                                      interpolation=cv2.INTER_AREA)))
            bg_src.append(kind)

        # hard negatives: what the proposal stage ACTUALLY returns here and
        # that is not a sign. Nothing invented can match these.
        if len(ng) < n_neg:
            from . import propose as PR
            small = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2),
                               interpolation=cv2.INTER_AREA)
            sb = [(x // 2, y // 2, w // 2, h // 2) for x, y, w, h in boxes]
            try:
                cands = PR.candidates(small)
            except Exception:
                cands = []
            rng.shuffle(cands)
            taken = 0
            for c in cands:
                if taken >= per_ng or len(ng) >= n_neg:
                    break
                if _overlaps(c["bbox"], sb, pad=0.6):
                    continue
                cr, _ = PR.crop_of(small, c)
                if cr is None or cr.size == 0:
                    continue
                ng.append(_enc(cv2.resize(cr, (crop, crop),
                                          interpolation=cv2.INTER_AREA)))
                ng_src.append(kind)
                taken += 1
        if verbose and done % 500 == 0:
            print(f"  {done}/{len(frames)} frames  bg {len(bg)}  "
                  f"neg {len(ng)}  sign {len(sg)}  light {len(lt)}", flush=True)

    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, "real.npz"),
             bg=np.array(bg, dtype=object), bg_src=np.array(bg_src),
             sign=np.array(sg, dtype=object),
             neg=np.array(ng, dtype=object), neg_src=np.array(ng_src),
             light=np.array(lt, dtype=object),
             tile=tile, crop=crop, allow_pickle=True)
    if verbose:
        mb = sum(len(x) for x in bg + sg + ng + lt) / 1e6
        print(f"\ncached: {len(bg)} backgrounds, {len(sg)} real sign crops, "
              f"{len(ng)} real negatives, {len(lt)} CARLA light crops "
              f"({mb:.0f} MB)")
        print(f"-> {os.path.join(CACHE, 'real.npz')}")


# ===================================================================== #
#  LOADING                                                              #
# ===================================================================== #
_REAL = None


def load(verbose=False):
    global _REAL
    if _REAL is None:
        p = os.path.join(CACHE, "real.npz")
        if not os.path.exists(p):
            _REAL = {"bg": [], "sign": [], "neg": [], "light": []}
        else:
            z = np.load(p, allow_pickle=True)
            _REAL = {k: list(z[k]) for k in ("bg", "sign", "neg", "light")}
            _REAL["bg_src"] = list(z["bg_src"]) if "bg_src" in z.files else []
            if verbose:
                print({k: len(v) for k, v in _REAL.items()})
    return _REAL


def dec(buf):
    a = np.frombuffer(buf, np.uint8)
    return cv2.imdecode(a, cv2.IMREAD_COLOR)


def have_real():
    r = load()
    return len(r["bg"]) > 0


def random_bg(rng, h, w, prefer=None):
    """A real road background, scaled to the size asked for."""
    r = load()
    if not r["bg"]:
        return None
    pool = r["bg"]
    idx = int(rng.integers(len(pool)))
    im = dec(pool[idx])
    if im is None:
        return None
    H, W = im.shape[:2]
    s = min(H, W)
    if s > max(h, w):
        y = int(rng.integers(0, H - max(h, 1) + 1)) if H > h else 0
        x = int(rng.integers(0, W - max(w, 1) + 1)) if W > w else 0
        im = im[y:y + h, x:x + w]
    if im.shape[0] != h or im.shape[1] != w:
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA
                        if im.shape[0] > h else cv2.INTER_LINEAR)
    return im


def random_neg(rng, out=64):
    r = load()
    if not r["neg"]:
        return None
    im = dec(r["neg"][int(rng.integers(len(r["neg"])))])
    if im is None:
        return None
    return cv2.resize(im, (out, out), interpolation=cv2.INTER_AREA)


def random_real_sign(rng, out=64):
    r = load()
    if not r["sign"]:
        return None
    im = dec(r["sign"][int(rng.integers(len(r["sign"])))])
    if im is None:
        return None
    return cv2.resize(im, (out, out), interpolation=cv2.INTER_AREA)


def random_light(rng, out=48):
    r = load()
    if not r["light"]:
        return None
    im = dec(r["light"][int(rng.integers(len(r["light"])))])
    if im is None:
        return None
    return cv2.resize(im, (out, out), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "prep":
        build()
    else:
        print(f"IDD pairs      {len(idd_pairs())}")
        print(f"CARLA pairs    {len(carla_pairs())}")
        print(f"misc images    {len(misc_images())}")
        f = seawoods_faces()
        print(f"Seawoods faces {len(f)}: "
              f"{sorted({c for c, v, _ in f})}")
        r = load(verbose=False)
        print({k: len(v) for k, v in r.items() if k != 'bg_src'})
