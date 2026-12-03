"""
dataset - builds and caches the training set.

Generation is the expensive part (a few hundred microseconds a crop, times
hundreds of thousands), so it happens once, in parallel, into .npy files.
Re-running with the same seed and the same counts reproduces the set
exactly, which is what makes an accuracy figure comparable between runs.

Class balance is deliberate and not uniform:
  * every sign class gets the same number of crops, so a rare sign is not
    drowned by a common one - this is the single change the previous
    build's notes identified as the biggest unexploited win;
  * negatives get roughly a third of the total, because on real footage
    the proposal stage returns far more junk than signs, and a classifier
    that has not been shown enough junk reports it;
  * the validation set is generated from a disjoint seed range, so nothing
    measured has been trained on.
"""
import os
import sys
import numpy as np

from . import realdata as RD
from . import scenegen as SX
from . import signgen as SG

CROP = 64        # was 48. The symbol inside a warning triangle is about
                 # a third of the plate, so at 48 px it had ~16 px to be
                 # read in - and the measured confusions were almost all
                 # triangle-against-triangle.
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.path.dirname(HERE), "data")


def _one(args):
    """-> (image, label, region, issign, px, has_class)

    has_class = 0 marks a crop whose CLASS is unknown but whose
    signness is known. Real photographs of Indian signs come that way: the
    dataset says 'a sign is here' and nothing about which one. They are far
    too valuable to throw away - 9,000 real signs is the only real-world
    evidence this model gets - so they train the is-this-a-sign head and
    the class loss is masked off for them."""
    seed, kind, name = args
    rng = np.random.default_rng(seed)
    if kind == "pos":
        img, meta, px = SX.make_positive(name, rng, out=CROP)
        return (img, SG.LABEL_IDX[meta["name"]],
                SG.REGION_IDX[meta["region"]], 1, px, 1)
    if kind == "neg":
        img, k = SX.make_negative(rng, kind=name, out=CROP)
        return img, SG.LABEL_IDX[k], 0, 0, 0, 1
    if kind == "realsign":
        img = RD.random_real_sign(rng, out=CROP)
        if img is None:
            img, meta, px = SX.make_positive(str(rng.choice(SG.NAMES)), rng,
                                             out=CROP)
            return (img, SG.LABEL_IDX[meta["name"]],
                    SG.REGION_IDX[meta["region"]], 1, px, 1)
        return img, 0, 0, 1, 40, 0
    img = SX.make_negative(rng, kind=None, out=CROP)[0]
    return img, SG.LABEL_IDX[SG.BACKGROUND], 0, 0, 0, 1


def plan(per_class, neg_frac=0.42, real_sign_frac=0.10, seed0=0):
    jobs = []
    for n in SG.NAMES:
        for i in range(per_class):
            jobs.append((seed0 + len(jobs), "pos", n))
    n_pos = len(jobs)
    n_neg = int(n_pos * neg_frac)
    for i in range(n_neg):
        k = SG.NEGATIVE[i % len(SG.NEGATIVE)]
        jobs.append((seed0 + len(jobs), "neg", k))
    for i in range(n_neg // 4):
        jobs.append((seed0 + len(jobs), "bg", None))
    if RD.have_real():
        for i in range(int(n_pos * real_sign_frac)):
            jobs.append((seed0 + len(jobs), "realsign", None))
    return jobs


def build(per_class, seed0, tag, workers=None):
    jobs = plan(per_class, seed0=seed0)
    rng = np.random.default_rng(seed0 + 999983)
    rng.shuffle(jobs)
    n = len(jobs)
    X = np.zeros((n, CROP, CROP, 3), np.uint8)
    y = np.zeros(n, np.int16)
    reg = np.zeros(n, np.int8)
    issign = np.zeros(n, np.int8)
    px = np.zeros(n, np.int16)
    hascls = np.ones(n, np.int8)

    workers = workers or max(1, (os.cpu_count() or 2))
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for i, out in enumerate(pool.imap(_one, jobs, chunksize=256)):
                X[i], y[i], reg[i], issign[i], px[i], hascls[i] = out
                if (i + 1) % 20000 == 0:
                    print(f"  {tag}: {i+1}/{n}", flush=True)
    else:
        for i, j in enumerate(jobs):
            X[i], y[i], reg[i], issign[i], px[i], hascls[i] = _one(j)

    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, f"{tag}.npz"), X=X, y=y, reg=reg,
             issign=issign, px=px, hascls=hascls)
    print(f"{tag}: {n} crops  signs {int(issign.sum())}  "
          f"neg {int(n - issign.sum())}  "
          f"real-unlabelled {int((hascls == 0).sum())}  "
          f"-> data/{tag}.npz ({X.nbytes/1e6:.0f} MB)")
    return n


def build_digits(n, seed0, tag, workers=None):
    """Interiors of speed roundels, labelled with up to three digits."""
    from multiprocessing import Pool
    jobs = [(seed0 + i,) for i in range(n)]
    workers = workers or max(1, (os.cpu_count() or 2))
    X = np.zeros((n, 48, 48, 3), np.uint8)
    D = np.full((n, 3), 10, np.int8)          # 10 = blank
    V = np.zeros(n, np.int16)
    with Pool(workers) as pool:
        for i, (img, val) in enumerate(pool.imap(_digit_one, jobs,
                                                 chunksize=256)):
            X[i] = img
            V[i] = val
            s = str(val).rjust(3)
            D[i] = [10 if c == " " else int(c) for c in s]
            if (i + 1) % 20000 == 0:
                print(f"  {tag}: {i+1}/{n}", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, f"{tag}.npz"), X=X, D=D, V=V)
    print(f"{tag}: {n} interiors -> data/{tag}.npz")


def _digit_one(args):
    rng = np.random.default_rng(args[0])
    return SX.make_speed_interior(rng, out=48)


def _light_one(args):
    rng = np.random.default_rng(args[0])
    from . import lightgen as LG
    if rng.random() < 0.58:
        img, st = LG.make_positive(rng)
    elif rng.random() < 0.22 and RD.load()["light"]:
        # a real CARLA signal head. Its state is unknown, so it only
        # teaches "this IS a light"; the state head would need a label.
        im = RD.random_light(rng, out=LG.CROP)
        if im is None:
            img, st = LG.make_negative(rng)
        else:
            return im, -1
    else:
        img, st = LG.make_negative(rng)
    return img, LG.IDX[st]


def build_lights(n, seed0, tag, workers=None):
    from multiprocessing import Pool
    from . import lightgen as LG
    jobs = [(seed0 + i,) for i in range(n)]
    workers = workers or max(1, (os.cpu_count() or 2))
    X = np.zeros((n, LG.CROP, LG.CROP, 3), np.uint8)
    y = np.zeros(n, np.int16)
    with Pool(workers) as pool:
        for i, (img, lab) in enumerate(pool.imap(_light_one, jobs,
                                                 chunksize=256)):
            X[i] = img
            y[i] = lab
            if (i + 1) % 20000 == 0:
                print(f"  {tag}: {i+1}/{n}", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, f"{tag}.npz"), X=X, y=y)
    print(f"{tag}: {n} light crops -> data/{tag}.npz")


def load(tag):
    z = np.load(os.path.join(CACHE, f"{tag}.npz"))
    return {k: z[k] for k in z.files}


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "signs"):
        per = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
        build(per, seed0=1_000_000, tag="train")
        build(max(60, per // 7), seed0=80_000_000, tag="val")
    if what in ("all", "digits"):
        build_digits(60000, 300_000_000, "dtrain")
        build_digits(9000, 390_000_000, "dval")
    if what in ("all", "lights"):
        build_lights(70000, 500_000_000, "ltrain")
        build_lights(10000, 590_000_000, "lval")
