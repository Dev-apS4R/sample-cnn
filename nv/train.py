"""
train - fits SignNet and DigitNet, measures them, exports numpy weights.

    python -m nv.train signs  [epochs]
    python -m nv.train digits [epochs]
    python -m nv.train report

What is measured, and why these and not just "accuracy":

  top-1 on signs            the headline, but on its own it hides the thing
                            that actually ruins a run on real footage
  false alarms on negatives the rate at which junk is reported AS a sign at
                            the operating threshold. The previous build's
                            real-footage failure was 218 reported tracks of
                            which about 10 were signs; that is this number,
                            not top-1, and it is measured here on the
                            negative classes directly
  by apparent size          a sign 20 px across and one 100 px across are
                            different problems. One average over both tells
                            you nothing about where the limit is, and the
                            limit is what the operator needs to know
  region agreement          cheap sanity: a sign read as US-style on an
                            Indian road is a hint the reading is wrong
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import dataset as DS
from . import model as M
from . import signgen as SG

torch.set_num_threads(max(1, os.cpu_count() or 2))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "weights")
os.makedirs(OUT, exist_ok=True)

MEAN = np.array([0.46, 0.46, 0.46], np.float32)
STD = np.array([0.26, 0.26, 0.26], np.float32)


def to_tensor(X):
    """uint8 HWC BGR -> float CHW, normalised. One function, used by
    training and by the numpy runtime, so they cannot drift apart."""
    f = X.astype(np.float32) / 255.0
    f = (f - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(f.transpose(0, 3, 1, 2)))


# --------------------------------------------------------------- augment
def augment(x, rng):
    """Cheap on-the-fly jitter on top of the cached heavy augmentation.

    No horizontal flip. A flip turns 'turn left ahead' into 'turn right
    ahead' and 'curve left' into 'curve right' - it is a LABEL CHANGE, not
    an augmentation, and it is the single most common way a traffic-sign
    model gets quietly poisoned."""
    n = x.shape[0]
    if rng.random() < 0.9:
        ang = torch.from_numpy(
            (rng.random(n).astype(np.float32) * 2 - 1) * 0.10)
        sc = torch.from_numpy(1.0 + (rng.random(n).astype(np.float32) * 2 - 1)
                              * 0.10)
        tx = torch.from_numpy((rng.random(n).astype(np.float32) * 2 - 1) * 0.08)
        ty = torch.from_numpy((rng.random(n).astype(np.float32) * 2 - 1) * 0.08)
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.stack([torch.stack([cos, -sin, tx], 1),
                             torch.stack([sin, cos, ty], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False, padding_mode="border")
    if rng.random() < 0.7:                                  # photometric
        g = torch.from_numpy(
            (1.0 + (rng.random((n, 1, 1, 1)).astype(np.float32) * 2 - 1) * 0.35))
        b = torch.from_numpy(
            ((rng.random((n, 1, 1, 1)).astype(np.float32) * 2 - 1) * 0.35))
        x = x * g + b
    if rng.random() < 0.35:                                 # cutout
        s = x.shape[-1]
        for i in range(0, n, 3):
            w = int(rng.integers(s // 8, s // 3))
            y0 = int(rng.integers(0, s - w)); x0 = int(rng.integers(0, s - w))
            x[i, :, y0:y0 + w, x0:x0 + w] = 0.0
    return x


class CosineHead(nn.Module):
    """Class prototypes on the unit sphere. Trained with a scaled cosine
    softmax, which pulls each class's embeddings into a tight cone - that
    tightness is exactly what the novelty gate measures at run time."""

    def __init__(self, n_cls, dim=96, scale=18.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_cls, dim) * 0.02)
        self.scale = scale

    def forward(self, e):
        return self.scale * (e @ F.normalize(self.W, dim=1).t())


# ----------------------------------------------------------------- eval
def evaluate(net, head, Xv, yv, rv, sv, pv, bs=512, thr=0.5, hc=None):
    net.eval()
    P, S, R, E = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(Xv), bs):
            x = to_tensor(Xv[i:i + bs])
            c, s, r, e = net(x)
            P.append(F.softmax(c, 1).numpy())
            S.append(torch.sigmoid(s).numpy())
            R.append(r.argmax(1).numpy())
            E.append(e.numpy())
    P = np.concatenate(P); S = np.concatenate(S)
    R = np.concatenate(R); E = np.concatenate(E)
    pred = P.argmax(1); conf = P.max(1)

    known = np.ones(len(yv), bool) if hc is None else (np.asarray(hc) == 1)
    sign_all = sv == 1
    sign = sign_all & known
    rep = np.array([lab in SG.REPORTABLE for lab in SG.ALL_LABELS])
    out = {
        "n_val": int(len(yv)),
        "top1_signs": float((pred[sign] == yv[sign]).mean()),
        "top1_all": float((pred[known] == yv[known]).mean()),
        "signness_acc": float(((S >= thr) == sign_all).mean()),
        "signness_on_real": float((S[sign_all & ~known] >= thr).mean())
        if (sign_all & ~known).any() else None,
        "neg_kept_quiet": float((~rep[pred[~sign_all]]).mean()),
        "region_acc": float((R[sign] == rv[sign]).mean()),
    }
    # the number that actually decides a run: junk reported as a real sign
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        fired = rep[pred] & (conf >= t) & (S >= 0.5)
        out[f"fp_rate@{t}"] = float(fired[~sign_all].mean())
        out[f"recall@{t}"] = float((fired & (pred == yv))[sign].mean())
    buckets = [(0, 24), (24, 36), (36, 56), (56, 90), (90, 999)]
    out["by_size"] = {}
    for lo, hi in buckets:
        m = sign & (pv >= lo) & (pv < hi)
        if m.sum() > 10:
            out["by_size"][f"{lo}-{hi}px"] = [
                int(m.sum()), round(float((pred[m] == yv[m]).mean()), 3)]
    # worst classes and what they are mistaken for
    worst = []
    for ci in np.unique(yv[sign]):
        m = yv == ci
        if m.sum() < 15:
            continue
        acc = float((pred[m] == ci).mean())
        wrong = pred[m][pred[m] != ci]
        top = ""
        if len(wrong):
            u, c = np.unique(wrong, return_counts=True)
            top = SG.ALL_LABELS[int(u[c.argmax()])]
        worst.append((acc, SG.ALL_LABELS[int(ci)], top, int(m.sum())))
    worst.sort()
    out["worst"] = [[round(a, 3), n, t, k] for a, n, t, k in worst[:14]]
    return out, E, pred, conf, S


def build_bank(E, y, sv, per_class=80, seed=0):
    """A reference bank of embeddings, for open-set rejection at run time.

    A softmax has to return one of its classes. Asking instead 'how close is
    this to anything that really was this class during training' is a
    different question with a different failure mode, and combining the two
    is what cut the previous build's real-footage false detections by 90%."""
    rng = np.random.default_rng(seed)
    bank, names, offs = [], [], [0]
    for ci in range(len(SG.ALL_LABELS)):
        if SG.ALL_LABELS[ci] not in SG.REPORTABLE:
            continue
        m = np.where((y == ci) & (sv == 1))[0]
        if len(m) == 0:
            continue
        pick = rng.choice(m, size=min(per_class, len(m)), replace=False)
        bank.append(E[pick].astype(np.float16))
        names.append(SG.ALL_LABELS[ci])
        offs.append(offs[-1] + len(pick))
    return (np.concatenate(bank) if bank else np.zeros((0, 96), np.float16),
            names, np.array(offs, np.int32))


# ---------------------------------------------------------------- signs
def train_signs(epochs=14, bs=256, lr=3e-3, seed=0):
    tr = DS.load("train"); va = DS.load("val")
    X, y, reg, sv = tr["X"], tr["y"].astype(np.int64), tr["reg"].astype(np.int64), tr["issign"]
    hc = tr.get("hascls", np.ones(len(X), np.int8))
    Xv, yv, rv, svv, pv = (va["X"], va["y"].astype(np.int64),
                           va["reg"].astype(np.int64), va["issign"], va["px"])
    hcv = va.get("hascls", np.ones(len(Xv), np.int8))
    # Crops whose class is unknown (real photographs of signs) are held out
    # of every CLASS measurement; they still count for signness.
    n = len(X)
    print(f"train {n} crops ({int(sv.sum())} signs, "
          f"{int((hc == 0).sum())} real class-unlabelled), val {len(Xv)}")

    net = M.SignNet(len(SG.ALL_LABELS))
    head = CosineHead(len(SG.ALL_LABELS))
    print(f"SignNet {M.count_params(net)/1000:.0f}k params, "
          f"{torch.get_num_threads()} threads")
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()),
                            lr=lr, weight_decay=1e-4)
    steps = (n // bs) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(1, steps), pct_start=0.18)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    yt = torch.from_numpy(y); rt = torch.from_numpy(reg)
    st = torch.from_numpy(sv.astype(np.float32))
    ht = torch.from_numpy(hc.astype(bool))

    t0 = time.time()
    for ep in range(epochs):
        net.train()
        order = rng.permutation(n)
        tot = cnt = 0.0
        te = time.time()
        for bi in range(0, n - bs + 1, bs):
            idx = order[bi:bi + bs]
            x = augment(to_tensor(X[idx]), rng)
            c, s, r, e = net(x)
            m = st[idx] > 0.5
            k = ht[idx]
            loss = 0.5 * bce(s, st[idx])
            if k.any():
                loss = loss + ce(c[k], yt[idx][k]) \
                    + 0.35 * ce(head(e)[k], yt[idx][k])
            mk = m & k
            if mk.any():
                loss = loss + 0.15 * ce(r[mk], rt[idx][mk])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); sched.step()
            tot += float(loss); cnt += 1
        res, *_ = evaluate(net, head, Xv, yv, rv, svv, pv, hc=hcv)
        print(f"  ep{ep+1:>2}/{epochs} loss {tot/max(cnt,1):.3f}  "
              f"top1 {res['top1_signs']:.3f}  signness {res['signness_acc']:.3f}"
              f"  fp@0.7 {res['fp_rate@0.7']:.4f}  "
              f"{time.time()-te:.0f}s", flush=True)
        # Checkpoint EVERY epoch. An epoch here is about nine minutes on
        # two cores, and the original code saved only after the final one
        # - so a run stopped at any point left nothing at all behind.
        torch.save({"net": net.state_dict(), "head": head.state_dict(),
                    "epoch": ep + 1},
                   os.path.join(OUT, "signnet_ckpt.pt"))
    print(f"trained in {(time.time()-t0)/60:.1f} min")

    res, E, pred, conf, S = evaluate(net, head, Xv, yv, rv, svv, pv, hc=hcv)
    # the bank is built from TRAINING embeddings, never validation ones
    net.eval()
    Et = []
    with torch.no_grad():
        for i in range(0, n, 512):
            Et.append(net(to_tensor(X[i:i + 512]))[3].numpy())
    Et = np.concatenate(Et)
    bank, bnames, boffs = build_bank(Et, y, sv * (hc == 1))

    # novelty threshold: set on held-out SIGNS only, to keep 95% of them
    nov = novelty(E, pred, bank, bnames, boffs)
    keep = nov[(svv == 1) & (hcv == 1)]
    thr = float(np.quantile(keep, 0.95)) if len(keep) else 1.0
    res["novelty_thr"] = round(thr, 4)
    res["novelty_keeps_signs"] = round(float((keep <= thr).mean()), 4)
    nneg = nov[svv == 0]
    res["novelty_keeps_neg"] = round(float((nneg <= thr).mean()), 4)

    meta = {"labels": SG.ALL_LABELS, "reportable": sorted(SG.REPORTABLE),
            "regions": SG.REGIONS, "size": DS.CROP,
            "mean": MEAN.tolist(), "std": STD.tolist(),
            "novelty_thr": thr, "metrics": res}
    p = M.export_npz(net, os.path.join(OUT, "signnet.npz"), meta)
    np.savez_compressed(os.path.join(OUT, "signbank.npz"), vecs=bank,
                        classes=np.array(bnames), offsets=boffs,
                        thr=np.float32(thr))
    o = M.export_onnx(net, os.path.join(OUT, "signnet.onnx"))
    torch.save(net.state_dict(), os.path.join(OUT, "signnet.pt"))
    json.dump(res, open(os.path.join(OUT, "signnet_metrics.json"), "w"),
              indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "worst"}, indent=2))
    print("weakest classes (acc, class, usually mistaken for, n):")
    for w in res["worst"]:
        print("   ", w)
    print(f"wrote {p}\nonnx: {o}")
    return res


def novelty(E, pred, bank, bnames, boffs):
    """1 - best cosine to any reference embedding of the predicted class."""
    out = np.ones(len(E), np.float32)
    if len(bank) == 0:
        return out * 0
    idx = {n: i for i, n in enumerate(bnames)}
    Eb = bank.astype(np.float32)
    for i, name in enumerate(bnames):
        ci = SG.LABEL_IDX[name]
        sel = np.where(pred == ci)[0]
        if sel.size == 0:
            continue
        Mb = Eb[boffs[i]:boffs[i + 1]]
        out[sel] = 1.0 - (E[sel] @ Mb.T).max(axis=1)
    out[~np.isin(pred, [SG.LABEL_IDX[n] for n in bnames])] = 0.0
    return out


# --------------------------------------------------------------- digits
def train_digits(epochs=10, bs=256, lr=3e-3, seed=0):
    tr = DS.load("dtrain"); va = DS.load("dval")
    X, D = tr["X"], tr["D"].astype(np.int64)
    Xv, Dv, Vv = va["X"], va["D"].astype(np.int64), va["V"]
    n = len(X)
    net = M.DigitNet()
    print(f"DigitNet {M.count_params(net)/1000:.0f}k params, "
          f"{n} interiors, val {len(Xv)}")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(1, (n // bs) * epochs), pct_start=0.2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.03)
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    Dt = torch.from_numpy(D)
    for ep in range(epochs):
        net.train(); order = rng.permutation(n); tot = cnt = 0.0
        for bi in range(0, n - bs + 1, bs):
            idx = order[bi:bi + bs]
            x = augment(to_tensor(X[idx]), rng)
            dg, ok = net(x)
            loss = sum(ce(dg[:, k], Dt[idx][:, k]) for k in range(3)) / 3.0
            loss = loss + 0.3 * bce(ok, torch.ones_like(ok))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sched.step()
            tot += float(loss); cnt += 1
        acc = digit_eval(net, Xv, Dv, Vv)
        print(f"  ep{ep+1:>2}/{epochs} loss {tot/max(cnt,1):.3f}  "
              f"value exact {acc['exact']:.3f}  digit {acc['digit']:.3f}",
              flush=True)
    acc = digit_eval(net, Xv, Dv, Vv)
    meta = {"size": 48, "slots": 3, "mean": MEAN.tolist(),
            "std": STD.tolist(), "metrics": acc}
    M.export_npz(net, os.path.join(OUT, "digitnet.npz"), meta)
    M.export_onnx(net, os.path.join(OUT, "digitnet.onnx"))
    torch.save(net.state_dict(), os.path.join(OUT, "digitnet.pt"))
    json.dump(acc, open(os.path.join(OUT, "digitnet_metrics.json"), "w"),
              indent=2)
    print(json.dumps(acc, indent=2))
    return acc


def digit_eval(net, Xv, Dv, Vv, bs=512):
    net.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(Xv), bs):
            dg, ok = net(to_tensor(Xv[i:i + bs]))
            P.append(torch.softmax(dg, 2).numpy())
    P = np.concatenate(P)
    pred = P.argmax(2)
    digit = float((pred == Dv).mean())
    vals = []
    for row in pred:
        s = "".join("" if d == 10 else str(d) for d in row)
        vals.append(int(s) if s.isdigit() else -1)
    vals = np.array(vals)
    out = {"digit": round(digit, 4),
           "exact": round(float((vals == Vv).mean()), 4)}
    conf = P.max(2).min(1)
    for t in (0.5, 0.7, 0.85):
        m = conf >= t
        out[f"exact@{t}"] = [round(float(m.mean()), 3),
                             round(float((vals[m] == Vv[m]).mean()), 4)
                             if m.any() else 0.0]
    return out


# --------------------------------------------------------------- lights
def train_lights(epochs=10, bs=256, lr=3e-3, seed=0):
    from . import lightgen as LG
    tr = DS.load("ltrain"); va = DS.load("lval")
    X, y = tr["X"], tr["y"].astype(np.int64)
    Xv, yv = va["X"], va["y"].astype(np.int64)
    n = len(X)
    net = M.LightNet(len(LG.CLASSES))
    print(f"LightNet {M.count_params(net)/1000:.0f}k params, {n} crops, "
          f"val {len(Xv)}")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(1, (n // bs) * epochs), pct_start=0.2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.04)
    rng = np.random.default_rng(seed)
    yt = torch.from_numpy(y)
    notlight = LG.IDX["not_light"]
    for ep in range(epochs):
        net.train(); order = rng.permutation(n); tot = cnt = 0.0
        for bi in range(0, n - bs + 1, bs):
            idx = order[bi:bi + bs]
            x = augment(to_tensor(X[idx]), rng)
            logits = net(x)
            lab = yt[idx]
            known = lab >= 0
            loss = ce(logits[known], lab[known]) if known.any() \
                else logits.sum() * 0.0
            # A real CARLA signal head with no state label still carries
            # one fact: it is a light. Pushing P(not_light) down on it is
            # the only supervision it can honestly give.
            if (~known).any():
                p = torch.softmax(logits[~known], 1)[:, notlight]
                loss = loss + 0.6 * (-torch.log(1 - p.clamp(max=1 - 1e-4))).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sched.step(); tot += float(loss); cnt += 1
        acc = light_eval(net, Xv[yv >= 0], yv[yv >= 0])
        print(f"  ep{ep+1:>2}/{epochs} loss {tot/max(cnt,1):.3f}  "
              f"acc {acc['acc']:.3f}  colour {acc['colour_acc']:.3f}  "
              f"false-light {acc['false_light_rate']:.4f}", flush=True)
    acc = light_eval(net, Xv[yv >= 0], yv[yv >= 0])
    meta = {"classes": LG.CLASSES, "size": LG.CROP, "mean": MEAN.tolist(),
            "std": STD.tolist(), "metrics": acc}
    M.export_npz(net, os.path.join(OUT, "lightnet.npz"), meta)
    M.export_onnx(net, os.path.join(OUT, "lightnet.onnx"))
    torch.save(net.state_dict(), os.path.join(OUT, "lightnet.pt"))
    json.dump(acc, open(os.path.join(OUT, "lightnet_metrics.json"), "w"),
              indent=2)
    print(json.dumps(acc, indent=2))
    return acc


def light_eval(net, Xv, yv, bs=512):
    from . import lightgen as LG
    net.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(Xv), bs):
            P.append(F.softmax(net(to_tensor(Xv[i:i + bs])), 1).numpy())
    P = np.concatenate(P); pred = P.argmax(1); conf = P.max(1)
    neg = yv == LG.IDX["not_light"]
    # what colour family the state implies - the thing a rule engine acts on
    fam = {LG.IDX[c]: ("red" if c.startswith("red") else
                       "amber" if c.startswith("amber") else
                       "green" if c.startswith("green") else "none")
           for c in LG.CLASSES}
    fp = np.array([fam[int(p)] for p in pred])
    ft = np.array([fam[int(t)] for t in yv])
    out = {"acc": round(float((pred == yv).mean()), 4),
           "colour_acc": round(float((fp[~neg] == ft[~neg]).mean()), 4),
           "false_light_rate": round(float((pred[neg] !=
                                            LG.IDX["not_light"]).mean()), 4)}
    for t in (0.6, 0.8, 0.9):
        m = conf >= t
        out[f"at{t}"] = {
            "kept": round(float(m.mean()), 3),
            "colour_acc": round(float((fp[m & ~neg] == ft[m & ~neg]).mean()), 4)
            if (m & ~neg).any() else 0.0,
            "false_light": round(float((pred[m & neg] !=
                                        LG.IDX["not_light"]).mean()), 4)
            if (m & neg).any() else 0.0}
    # the one that matters most: calling red when it is green, or vice versa
    rg = ((ft == "red") & (fp == "green")) | ((ft == "green") & (fp == "red"))
    out["red_green_confusion"] = round(float(rg.mean()), 5)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "signs"
    ep = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if what == "signs":
        train_signs(epochs=ep or 14)
    elif what == "digits":
        train_digits(epochs=ep or 10)
    elif what == "lights":
        train_lights(epochs=ep or 10)
    elif what == "report":
        for f in ("signnet_metrics.json", "digitnet_metrics.json",
                  "lightnet_metrics.json"):
            p = os.path.join(OUT, f)
            if os.path.exists(p):
                print(f"== {f}"); print(open(p).read())
