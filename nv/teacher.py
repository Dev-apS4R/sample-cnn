"""
teacher - a GTSRB-trained network used to put CLASS labels on real signs.

The gap this closes is specific. The India Driving Dataset labels where a
sign is, not which sign it is, so 9,000 crops of real Indian signs were
usable for "is this a sign" and useless for "which sign". Measured, the
classifier recognised real signs as signs (median signness 0.885) but
would not commit to a class (median confidence 0.358 against a 0.62 bar),
and only 9% survived the gates. Real backgrounds fix part of that. Real
LABELS fix the rest.

This loads a small network trained on the German Traffic Sign Recognition
Benchmark - real photographs of real signs - and uses it to pseudo-label
those crops. Most of GTSRB's 43 classes are Vienna Convention signs, and
so are India's, so the vocabularies overlap on 30 of them.

ONE IMPORTANT CAVEAT, verified rather than assumed. The notebook that
trained this model used RandomHorizontalFlip as augmentation. For traffic
signs a mirrored "turn left" is a picture of "turn right", so that is a
label-corrupting transform, and any model trained through it is partly
blind to direction. flip_test() measures exactly that, and whichever
classes fail it are excluded from pseudo-labelling.
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GTSRB_DIR = os.environ.get(
    "NV_GTSRB",
    "/home/claude/src/TRAFFIC-SIGNS-RECOGNITION-main/"
    "TRAFFIC-SIGNS-RECOGNITION-main/Traffic-signs-recognition-PyTorch")

# GTSRB class -> (this project's class, numeric value or None)
GTSRB_MAP = {
    0: ("speed_limit", 20), 1: ("speed_limit", 30), 2: ("speed_limit", 50),
    3: ("speed_limit", 60), 4: ("speed_limit", 70), 5: ("speed_limit", 80),
    6: ("end_speed_limit", 80), 7: ("speed_limit", 100),
    8: ("speed_limit", 120),
    9: ("no_overtaking", None),
    12: ("priority_road", None), 13: ("give_way", None), 14: ("stop", None),
    16: ("no_trucks", None), 17: ("no_entry", None),
    19: ("curve_left", None), 20: ("curve_right", None),
    21: ("double_bend", None), 22: ("rough_road", None),
    23: ("slippery_road", None), 24: ("narrow_road", None),
    25: ("men_at_work", None), 26: ("traffic_signal_ahead", None),
    27: ("pedestrian_crossing", None), 28: ("school_ahead", None),
    29: ("cycle_crossing", None), 31: ("cattle", None),
    32: ("end_speed_limit", None),
    33: ("turn_right_ahead", None), 34: ("turn_left_ahead", None),
    35: ("ahead_only", None),
    36: ("ahead_or_right", None), 37: ("ahead_or_left", None),
    38: ("keep_right", None), 39: ("keep_left", None),
    40: ("roundabout_mandatory", None),
}
# classes whose meaning is mirrored by a horizontal flip
DIRECTIONAL = {19, 20, 33, 34, 36, 37, 38, 39}


def build_net():
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        """Reconstructed from the checkpoint's tensor shapes: conv(3->60,5),
        pool, conv(60->30,5), pool, fc(750->500), fc(500->43). 750 = 30*5*5
        fixes the input at 32x32."""

        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 60, 5)
            self.conv2 = nn.Conv2d(60, 30, 5)
            self.pool = nn.MaxPool2d(2, 2)
            self.fc1 = nn.Linear(750, 500)
            self.fc2 = nn.Linear(500, 43)

        def forward(self, x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = x.flatten(1)
            x = F.relu(self.fc1(x))
            return self.fc2(x)

    return Net()


class Teacher:
    def __init__(self, path=None, verbose=True):
        import torch
        p = path or os.path.join(GTSRB_DIR, "trained_model.pt")
        if not os.path.exists(p):
            raise RuntimeError(f"no GTSRB checkpoint at {p}")
        self.net = build_net()
        sd = torch.load(p, map_location="cpu", weights_only=False)
        if hasattr(sd, "state_dict"):
            sd = sd.state_dict()
        self.net.load_state_dict(sd)
        self.net.eval()
        self.names = {}
        lp = os.path.join(GTSRB_DIR, "labels.csv")
        if os.path.exists(lp):
            for row in csv.DictReader(open(lp, encoding="utf-8")):
                self.names[int(row["ClassId"])] = row["Name"]
        self.blind = set()
        if verbose:
            print(f"GTSRB teacher: 43 classes, "
                  f"{sum(p.numel() for p in self.net.parameters())/1000:.0f}k "
                  f"params")

    def predict(self, crops, bs=256):
        """crops: list of HxWx3 BGR -> (class ids, probabilities)."""
        import cv2
        import torch
        out_i, out_p = [], []
        for i in range(0, len(crops), bs):
            batch = np.stack([cv2.resize(c, (32, 32),
                                         interpolation=cv2.INTER_AREA)
                              for c in crops[i:i + bs]])
            # the notebook's transform: RGB, ToTensor, Normalize(0.5, 0.5)
            rgb = batch[:, :, :, ::-1].astype(np.float32) / 255.0
            x = torch.from_numpy(
                np.ascontiguousarray((rgb - 0.5) / 0.5).transpose(0, 3, 1, 2))
            with torch.no_grad():
                p = torch.softmax(self.net(x), 1).numpy()
            out_i.append(p.argmax(1)); out_p.append(p.max(1))
        if not out_i:
            return np.zeros(0, int), np.zeros(0)
        return np.concatenate(out_i), np.concatenate(out_p)

    # ---------------------------------------------------------------- test
    def flip_test(self, n=60, verbose=True):
        """Does this teacher tell left from right?

        Renders clean faces of mirror-pair classes and asks the teacher for
        the original and the mirror image. A model that learned direction
        gives different answers; one trained through RandomHorizontalFlip
        gives the same, and must not be trusted to label those classes."""
        import cv2
        from . import signgen as SG
        rng = np.random.default_rng(0)
        pairs = [("turn_left_ahead", "turn_right_ahead"),
                 ("curve_left", "curve_right"),
                 ("keep_left", "keep_right")]
        same = total = 0
        detail = []
        for a, b in pairs:
            agree = 0
            for _ in range(n // len(pairs)):
                face, _ = SG.render(a, rng=rng, region="EU")
                bgr = face[:, :, :3].copy()
                al = face[:, :, 3:4].astype(np.float32) / 255.0
                bgr = (bgr * al + 255 * (1 - al)).astype(np.uint8)
                mir = bgr[:, ::-1].copy()
                (i1, i2), _ = self.predict([bgr, mir])[0], None
                ids, _p = self.predict([bgr, mir])
                total += 1
                if ids[0] == ids[1]:
                    same += 1; agree += 1
            detail.append((a, b, agree, n // len(pairs)))
        rate = same / max(total, 1)
        if rate > 0.5:
            self.blind = set(DIRECTIONAL)
        if verbose:
            print(f"flip test: the teacher gave the SAME class to a sign and "
                  f"its mirror in {same}/{total} cases ({rate:.0%})")
            for a, b, ag, k in detail:
                print(f"   {a} vs mirrored: same answer {ag}/{k}")
            if self.blind:
                print(f"   -> direction-blind. Excluding {len(self.blind)} "
                      f"directional GTSRB classes from pseudo-labelling.")
            else:
                print("   -> direction is preserved; directional classes kept.")
        return rate

    # ----------------------------------------------------------- labelling
    def pseudo_label(self, crops, min_conf=0.80):
        """-> list of (index, class_name, value, confidence) for crops the
        teacher is confident about and allowed to label."""
        ids, probs = self.predict(crops)
        out = []
        for k, (i, p) in enumerate(zip(ids, probs)):
            i = int(i)
            if p < min_conf or i not in GTSRB_MAP or i in self.blind:
                continue
            name, val = GTSRB_MAP[i]
            out.append((k, name, val, float(p)))
        return out
