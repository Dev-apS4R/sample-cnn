"""
evalclasses - per-class accuracy, and the difference the threshold makes.

Top-1 over every crop answers a question nobody asks. The detector never
reports a crop it is unsure about: a detection must clear a confidence
floor AND the open-set novelty gate AND persist across frames. So the
figure that describes the system is the accuracy of what it ACTUALLY
REPORTS, and the two differ enormously - measured here, pedestrian_crossing
is 0.51 over all crops and 0.96 over the ones it reports.

Both are printed, because both are true and they say different things:

    top1        how often it is right if forced to answer, which is a
                statement about the network
    at-gate     how often what it reports is right, which is a statement
                about the system, and is what a user experiences
    coverage    what fraction it reports at all, which is the price paid
                for that precision

    python -m nv.evalclasses            [n_crops]
"""
import json
import os
import sys

import numpy as np

from . import signgen as SG
from .infer import SignModel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# The classes the rules engine actually acts on. A mistake here changes a
# verdict; a mistake on 'loose_gravel' does not.
CRITICAL = [
    "stop", "give_way", "no_entry", "wrong_way", "one_way",
    "no_left_turn", "no_right_turn", "no_u_turn", "no_overtaking",
    "no_parking", "no_stopping", "speed_limit", "end_speed_limit",
    "turn_left_ahead", "turn_right_ahead", "ahead_only",
    "keep_left", "keep_right", "ahead_or_left", "ahead_or_right",
    "pedestrian_crossing", "school_ahead", "traffic_signal_ahead",
    "railway_gated", "railway_ungated",
]


def run(n=8000, conf=0.62, out=None, verbose=True):
    m = SignModel(verbose=verbose)
    z = np.load(os.path.join(ROOT, "data", "val.npz"))
    X, y, sv = z["X"], z["y"], z["issign"]
    rng = np.random.default_rng(0)
    sel = np.where(sv == 1)[0]
    if n and n < len(sel):
        sel = rng.choice(sel, size=n, replace=False)
    names, confs, novs = [], [], []
    for i in range(0, len(sel), 400):
        idx = sel[i:i + 400]
        r = m.predict([X[j] for j in idx])
        names.append(r["name"]); confs.append(r["conf"]); novs.append(r["novelty"])
    names = np.concatenate(names); confs = np.concatenate(confs)
    novs = np.concatenate(novs)
    truth = np.array([SG.ALL_LABELS[i] for i in y[sel]])
    gate = (confs >= conf) & (novs <= (m.nov_thr if m.nov_thr is not None else 1.0))

    rows = {}
    for c in sorted(set(truth.tolist())):
        mk = truth == c
        if mk.sum() < 5:
            continue
        g = mk & gate
        rows[c] = {
            "n": int(mk.sum()),
            "top1": round(float((names[mk] == c).mean()), 3),
            "at_gate": round(float((names[g] == c).mean()), 3) if g.sum() else None,
            "coverage": round(float(g.sum() / mk.sum()), 3),
            "critical": c in CRITICAL,
        }
        wrong = names[mk][names[mk] != c]
        if len(wrong):
            u, cn = np.unique(wrong, return_counts=True)
            rows[c]["confused_with"] = str(u[cn.argmax()])

    crit = np.isin(truth, CRITICAL)
    summary = {
        "n": int(len(sel)), "conf": conf,
        "top1_all": round(float((names == truth).mean()), 3),
        "top1_critical": round(float((names[crit] == truth[crit]).mean()), 3),
        "at_gate_all": round(float((names[gate] == truth[gate]).mean()), 3),
        "at_gate_critical": round(float(
            (names[crit & gate] == truth[crit & gate]).mean()), 3),
        "coverage_all": round(float(gate.mean()), 3),
        "coverage_critical": round(float(gate[crit].mean()), 3),
    }
    res = {"summary": summary, "per_class": rows}
    if verbose:
        print(f"\n{len(sel)} held-out sign crops, gate = conf>={conf} "
              f"and novelty<={m.nov_thr}")
        print(f"{'class':24s} {'n':>4s} {'top1':>6s} {'at-gate':>8s} "
              f"{'cover':>6s}  confused with")
        for c, r in sorted(rows.items(),
                           key=lambda kv: (-kv[1]["critical"],
                                           -(kv[1]["at_gate"] or 0))):
            flag = "*" if r["critical"] else " "
            ag = f"{r['at_gate']:.3f}" if r["at_gate"] is not None else "   -  "
            print(f"{flag}{c:23s} {r['n']:4d} {r['top1']:6.3f} {ag:>8s} "
                  f"{r['coverage']:6.3f}  {r.get('confused_with','')}")
        print("\n* = a class the rules engine acts on\n")
        for k, v in summary.items():
            print(f"  {k:20s} {v}")
    out = out or os.path.join(ROOT, "weights", "perclass.json")
    json.dump(res, open(out, "w"), indent=1)
    if verbose:
        print(f"\nwrote {out}")
    return res


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
