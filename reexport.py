"""
reexport - rebuild the .npz and .onnx from the saved .pt checkpoints.

Needed whenever the export format changes after a training run, and used
once here because the l2_heads fix landed while signs were still training:
the running process had already imported the old exporter, so its .npz was
written without the marker that tells the numpy runtime to normalise the
embedding. The checkpoint itself is fine, so re-exporting is enough.
"""
import json
import os
import sys

import torch

from nv import model as M, signgen as SG, lightgen as LG
from nv.train import OUT, MEAN, STD


def one(kind):
    pt = os.path.join(OUT, f"{kind}net.pt")
    if not os.path.exists(pt):
        print(f"  {kind}: no checkpoint, skipped")
        return
    met = {}
    mp = os.path.join(OUT, f"{kind}net_metrics.json")
    if os.path.exists(mp):
        met = json.load(open(mp, encoding="utf-8"))
    if kind == "sign":
        net = M.SignNet(len(SG.ALL_LABELS))
        meta = {"labels": SG.ALL_LABELS, "reportable": sorted(SG.REPORTABLE),
                "regions": SG.REGIONS, "size": 48, "mean": MEAN.tolist(),
                "std": STD.tolist(), "metrics": met}
        bp = os.path.join(OUT, "signbank.npz")
        if os.path.exists(bp):
            import numpy as np
            meta["novelty_thr"] = float(np.load(bp)["thr"])
    elif kind == "light":
        net = M.LightNet(len(LG.CLASSES))
        meta = {"classes": LG.CLASSES, "size": LG.CROP, "mean": MEAN.tolist(),
                "std": STD.tolist(), "metrics": met}
    else:
        net = M.DigitNet()
        meta = {"size": 48, "slots": 3, "mean": MEAN.tolist(),
                "std": STD.tolist(), "metrics": met}
    net.load_state_dict(torch.load(pt, map_location="cpu"))
    M.export_npz(net, os.path.join(OUT, f"{kind}net.npz"), meta)
    o = M.export_onnx(net, os.path.join(OUT, f"{kind}net.onnx"))
    print(f"  {kind}: re-exported  (onnx: {os.path.basename(str(o))})")


if __name__ == "__main__":
    which = sys.argv[1:] or ["sign", "digit", "light"]
    print("re-exporting from checkpoints:")
    for k in which:
        one(k)
