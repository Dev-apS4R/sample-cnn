"""
finetune - teach the model from real footage.

This is the part that matters most for accuracy on an actual road, and it
is deliberately the simplest thing in the project to operate, because a
labelling workflow that is any effort at all does not get used.

    1.  python -m nv.finetune harvest drive.mp4 --out realdata
        Runs the proposal stage over a real clip and writes every candidate
        crop into a folder named after what the model currently thinks it
        is. Nothing is filtered by confidence: the crops it got WRONG are
        the entire point.

    2.  Look in realdata/. Drag any misfiled picture into the right folder.
        Anything that is not a sign goes in background/. Delete anything
        too blurred to judge - an unlabelled crop is better than a guessed
        one.

    3.  python -m nv.finetune train realdata
        Continues training from the current weights on the synthetic set
        PLUS the corrected real crops, oversampled, at a low learning rate,
        and writes new weights.

Why synthetic AND real rather than real alone: a few thousand corrected
crops from one city cannot support 88 classes, and training on them alone
would forget every class that city does not have. Mixing keeps the breadth
and adds the realism, and the oversampling factor is what trades between
them.

The corrections are worth more than their number suggests. They are
exactly the cases where the current model is wrong, so each one carries
more information than a random synthetic sample - this is hard-negative
mining with a human in the loop.
"""
import os
import shutil
import sys

import cv2
import numpy as np

from . import propose as PR
from . import signgen as SG
from .infer import SignModel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def harvest(video, out_dir, stride=6, max_crops=4000, min_px=16,
            model_dir=None):
    os.makedirs(out_dir, exist_ok=True)
    model = SignModel(model_dir)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    hud = PR.learn_static(video)
    print(f"{len(hud)} static region(s) ignored")
    n = saved = 0
    counts = {}
    while saved < max_crops:
        ok, frame = cap.read()
        if not ok:
            break
        if n % stride == 0:
            cands = PR.candidates(frame, hud=hud)
            crops, keep = [], []
            for c in cands:
                if min(c["bbox"][2], c["bbox"][3]) < min_px:
                    continue
                cr, _ = PR.crop_of(frame, c)
                if cr is None or cr.size == 0:
                    continue
                crops.append(cr); keep.append(c)
            if crops:
                r = model.predict(crops)
                for i, c in enumerate(keep):
                    name = str(r["name"][i])
                    conf = float(r["conf"][i])
                    sg = float(r["signness"][i])
                    d = os.path.join(out_dir, name)
                    os.makedirs(d, exist_ok=True)
                    fn = (f"t{n/fps:07.2f}_i{i:02d}_c{int(conf*100):03d}"
                          f"_s{int(sg*100):03d}.png")
                    cv2.imwrite(os.path.join(d, fn), crops[i])
                    counts[name] = counts.get(name, 0) + 1
                    saved += 1
                    if saved >= max_crops:
                        break
        n += 1
    cap.release()
    print(f"\n{saved} crops from {n} frames -> {out_dir}/")
    for k in sorted(counts, key=lambda x: -counts[x]):
        print(f"   {counts[k]:>5}  {k}")
    print("\nNow: move any misfiled picture into the right class folder.")
    print("Anything that is not a sign goes in 'background/'.")
    print(f"Valid folder names: {', '.join(SG.ALL_LABELS[:6])} ... "
          f"({len(SG.ALL_LABELS)} total, see nv/signgen.py)")
    return saved


def load_corrected(folder, size=48):
    X, y = [], []
    unknown = []
    for name in sorted(os.listdir(folder)):
        d = os.path.join(folder, name)
        if not os.path.isdir(d):
            continue
        if name not in SG.LABEL_IDX:
            unknown.append(name)
            continue
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            im = cv2.imread(os.path.join(d, f), cv2.IMREAD_COLOR)
            if im is None:
                continue
            X.append(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA))
            y.append(SG.LABEL_IDX[name])
    if unknown:
        print(f"! ignored {len(unknown)} folder(s) that are not class names: "
              f"{', '.join(unknown[:8])}")
    if not X:
        return np.zeros((0, size, size, 3), np.uint8), np.zeros(0, np.int64)
    return np.stack(X), np.array(y, np.int64)


def train(folder, epochs=4, oversample=8, lr=4e-4, bs=192, seed=0):
    import torch
    import torch.nn as nn
    from . import dataset as DS
    from . import model as M
    from .train import (to_tensor, augment, CosineHead, evaluate, build_bank,
                        novelty, OUT, MEAN, STD)
    torch.set_num_threads(max(1, os.cpu_count() or 2))

    Xr, yr = load_corrected(folder)
    if len(Xr) == 0:
        print(f"no labelled crops found in {folder}/ - nothing to learn from")
        return
    print(f"{len(Xr)} corrected real crops across "
          f"{len(set(yr.tolist()))} classes")

    tr = DS.load("train"); va = DS.load("val")
    Xs, ys = tr["X"], tr["y"].astype(np.int64)
    sv = tr["issign"]
    Xv, yv = va["X"], va["y"].astype(np.int64)

    # real crops repeated, so they are not lost in a synthetic majority
    idx_r = np.tile(np.arange(len(Xr)), oversample)
    X = np.concatenate([Xs, Xr[idx_r]])
    y = np.concatenate([ys, yr[idx_r]])
    is_real = np.concatenate([np.zeros(len(Xs), bool),
                              np.ones(len(idx_r), bool)])
    issign = np.concatenate([sv, np.array([
        1 if SG.ALL_LABELS[i] in SG.REPORTABLE else 0 for i in yr[idx_r]],
        np.int8)])
    print(f"fine-tuning on {len(X)} crops "
          f"({is_real.sum()} real after x{oversample} oversample)")

    net = M.SignNet(len(SG.ALL_LABELS))
    sd = os.path.join(OUT, "signnet.pt")
    if os.path.exists(sd):
        net.load_state_dict(torch.load(sd, map_location="cpu"))
        print("resumed from weights/signnet.pt")
    else:
        print("! no signnet.pt - training from scratch would need the full "
              "schedule; run 'python -m nv.train signs' first")
        return
    head = CosineHead(len(SG.ALL_LABELS))
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()),
                            lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    yt = torch.from_numpy(y)
    st = torch.from_numpy(issign.astype(np.float32))
    n = len(X)
    for ep in range(epochs):
        net.train()
        order = rng.permutation(n)
        tot = cnt = 0.0
        for bi in range(0, n - bs + 1, bs):
            i = order[bi:bi + bs]
            x = augment(to_tensor(X[i]), rng)
            c, s, r, e = net(x)
            loss = ce(c, yt[i]) + 0.5 * bce(s, st[i]) + 0.35 * ce(head(e), yt[i])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss); cnt += 1
        res, *_ = evaluate(net, head, Xv, yv, va["reg"].astype(np.int64),
                           va["issign"], va["px"])
        print(f"  ep{ep+1}/{epochs} loss {tot/max(cnt,1):.3f}  "
              f"synthetic top1 {res['top1_signs']:.3f}  "
              f"fp@0.7 {res['fp_rate@0.7']:.4f}", flush=True)

    # rebuild the reference bank, otherwise the novelty gate is measuring
    # distances in a space the network no longer uses
    net.eval()
    Et = []
    with torch.no_grad():
        for i in range(0, len(Xs), 512):
            Et.append(net(to_tensor(Xs[i:i + 512]))[3].numpy())
    Et = np.concatenate(Et)
    bank, bnames, boffs = build_bank(Et, ys, sv)
    res, E, pred, conf, S = evaluate(net, head, Xv, yv,
                                     va["reg"].astype(np.int64),
                                     va["issign"], va["px"])
    nov = novelty(E, pred, bank, bnames, boffs)
    keep = nov[va["issign"] == 1]
    thr = float(np.quantile(keep, 0.95)) if len(keep) else 1.0

    import json
    meta = {"labels": SG.ALL_LABELS, "reportable": sorted(SG.REPORTABLE),
            "regions": SG.REGIONS, "size": 48, "mean": MEAN.tolist(),
            "std": STD.tolist(), "novelty_thr": thr, "metrics": res,
            "finetuned_on": os.path.abspath(folder),
            "real_crops": int(len(Xr))}
    shutil.copy(os.path.join(OUT, "signnet.npz"),
                os.path.join(OUT, "signnet.prev.npz"))
    M.export_npz(net, os.path.join(OUT, "signnet.npz"), meta)
    M.export_onnx(net, os.path.join(OUT, "signnet.onnx"))
    torch.save(net.state_dict(), os.path.join(OUT, "signnet.pt"))
    np.savez_compressed(os.path.join(OUT, "signbank.npz"), vecs=bank,
                        classes=np.array(bnames), offsets=boffs,
                        thr=np.float32(thr))
    json.dump(res, open(os.path.join(OUT, "signnet_metrics.json"), "w"),
              indent=2)
    print(f"\nwrote new weights (previous kept as signnet.prev.npz)")
    print(f"synthetic held-out top1 {res['top1_signs']:.3f}  "
          f"false alarms @0.7 {res['fp_rate@0.7']:.4f}")
    print("Note: the synthetic score is a REGRESSION check, not a measure of "
          "real-world accuracy.\nTo measure that, harvest a clip you have "
          "NOT trained on and count the mistakes by hand.")


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd = argv[0]
    if cmd == "harvest":
        import argparse
        ap = argparse.ArgumentParser(prog="nv.finetune harvest")
        ap.add_argument("video")
        ap.add_argument("--out", default=os.path.join(ROOT, "realdata"))
        ap.add_argument("--stride", type=int, default=6)
        ap.add_argument("--max", type=int, default=4000)
        a = ap.parse_args(argv[1:])
        harvest(a.video, a.out, stride=a.stride, max_crops=a.max)
    elif cmd == "train":
        import argparse
        ap = argparse.ArgumentParser(prog="nv.finetune train")
        ap.add_argument("folder", nargs="?",
                        default=os.path.join(ROOT, "realdata"))
        ap.add_argument("--epochs", type=int, default=4)
        ap.add_argument("--oversample", type=int, default=8)
        ap.add_argument("--lr", type=float, default=4e-4)
        a = ap.parse_args(argv[1:])
        train(a.folder, epochs=a.epochs, oversample=a.oversample, lr=a.lr)
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
