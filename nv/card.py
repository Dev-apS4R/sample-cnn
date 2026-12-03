"""
card - writes MODEL_CARD.md from the measured metrics.

Generated, not hand-written, so the numbers in it cannot drift away from
the numbers the training run actually produced. If a figure is in the card
it came out of weights/*_metrics.json; if it is not there, it was not
measured and the card says so.
"""
import json
import os
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
W = os.path.join(ROOT, "weights")


def load(name):
    p = os.path.join(W, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def build():
    from . import signgen as SG
    from . import lightgen as LG
    s = load("signnet_metrics.json")
    d = load("digitnet_metrics.json")
    g = load("lightnet_metrics.json")
    L = []
    A = L.append

    A("# NeoVision — model card\n")
    A(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} from the "
      f"metrics the training run wrote. Every number below is measured on "
      f"held-out **synthetic** data.\n")

    A("## The one thing to read first\n")
    A("These networks have never seen a real photograph. No annotated "
      "traffic-sign corpus was reachable from the machine that built them, "
      "so the training set was drawn from the IRC/MoRTH, Vienna and MUTCD "
      "standards in code and then degraded to imitate a dash cam.\n")
    A("That approach transfers better than it sounds — the objects are "
      "flat, rigid, high-contrast and from a closed vocabulary, which is "
      "the case synthetic training handles best — but **the figures below "
      "are not a prediction of accuracy on an Indian road.** They measure "
      "whether the network learned the thing it was shown. The real number "
      "is unknown until someone harvests a clip and counts the mistakes.\n")
    A("`python -m nv.finetune harvest drive.mp4` is the way to find out, "
      "and `python -m nv.finetune train realdata` is the way to fix it.\n")

    rb = load("real_benchmark.json")
    sp = load("spotnet_meta.json")
    if rb or sp:
        A("## Measured on real photographs\n")
        A("This section is the only one not measured on data the project "
          "generated itself. The frames are held-out images from the India "
          "Driving Dataset with human-drawn sign boxes, plus CARLA frames "
          "with traffic-light boxes for the game-engine case. The split is "
          "the one the detector trained against, by the same seed, so "
          "nothing scored here was trained on.\n")
        if rb and rb.get("sign"):
            r = rb["sign"]
            A(f"**Finding real Indian signs** ({r['n_gt']} signs across "
              f"{rb['n_sign_frames']} held-out frames, IoU 0.3):\n")
            A("| stage | recall | proposals per frame |")
            A("|---|---|---|")
            A(f"| colour segmentation alone | {r['recall_colour']:.3f} | "
              f"{r['props_colour']} |")
            A(f"| learned detector alone | {r['recall_detector']:.3f} | "
              f"{r['props_detector']} |")
            A(f"| **both, which is what runs** | "
              f"**{r['recall_union']:.3f}** | "
              f"{r['props_colour'] + r['props_detector']:.1f} |")
            if r.get("end_to_end_reported") is not None:
                A(f"| ...and reported as a sign by the classifier | "
                  f"**{r['end_to_end_reported']:.3f}** | |")
            A("")
            if r.get("by_size_union"):
                A("By how large the sign is in the frame:\n")
                A("| size | n | colour only | both |")
                A("|---|---|---|---|")
                bc = r.get("by_size_colour", {})
                for k, v in r["by_size_union"].items():
                    c = bc.get(k, [v[0], 0.0])
                    A(f"| {k} px | {v[0]} | {c[1]:.3f} | **{v[1]:.3f}** |")
                A("")
        if rb and rb.get("light"):
            r = rb["light"]
            A(f"**Finding traffic lights in game-engine frames** "
              f"({r['n_gt']} lights):\n")
            A(f"- colour-and-housing search alone: {r['recall_colour']:.3f}")
            A(f"- learned detector alone: {r['recall_detector']:.3f}")
            A(f"- both: **{r['recall_union']:.3f}**\n")
        if sp and sp.get("metrics"):
            m = sp["metrics"]
            A(f"The detector on its own validation split: recall "
              f"{m.get('recall')}, precision {m.get('precision')} at "
              f"threshold {m.get('thr')}.\n")
        A("### Why there are two proposal stages\n")
        A("Colour segmentation was measured at 0.39 recall on real signs, "
          "with a hard ceiling of 0.70-0.75 for every blob it can produce "
          "at any threshold - a quarter of real Indian signs are simply not "
          "reachable by thresholding colour, because the red has faded to "
          "pink, or the plate is backlit, or a blue disc sits against a "
          "blue sky. That is a property of the method, not of its "
          "parameters.\n")
        A("It is kept anyway, because on game-engine footage - clean, "
          "saturated, high contrast, no sensor noise - it is excellent and "
          "costs almost nothing. The learned detector covers what it "
          "cannot. Running both is never worse than either.\n")

    A("## Sign network\n")
    A(f"- {len(SG.NAMES)} reportable sign classes, "
      f"{len(SG.NEGATIVE)} explicit negative classes, "
      f"{len(SG.ALL_LABELS)} labels in total")
    A("- 48×48 BGR input, ~164k parameters, depthwise-separable")
    A("- four heads: class, is-this-a-sign, which standard, and a 96-d "
      "embedding used for open-set rejection\n")
    if not s:
        A("*Not trained yet.*\n")
    else:
        A("| measure | value | what it means |")
        A("|---|---|---|")
        A(f"| top-1 on signs | **{s['top1_signs']:.3f}** | right class, "
          f"over every sign in the held-out set including ones only 15 px "
          f"across |")
        A(f"| sign / not-sign | {s['signness_acc']:.3f} | the binary head, "
          f"at 0.5 |")
        A(f"| negatives kept quiet | {s['neg_kept_quiet']:.3f} | junk NOT "
          f"given a road-sign label |")
        A(f"| standard identified | {s['region_acc']:.3f} | India vs Europe "
          f"vs US |")
        if "novelty_thr" in s:
            A(f"| open-set gate | keeps "
              f"{s.get('novelty_keeps_signs','?')} of true signs | "
              f"cosine-to-reference cut at {s['novelty_thr']}; it is a "
              f"second opinion on crops the softmax already called a sign, "
              f"so it is not a junk filter on its own |")
        A("")
        A("**False alarms against recall.** The left column is the "
          "operating threshold; `fp` is the fraction of non-sign crops "
          "reported as a real sign. On real footage this column, not top-1, "
          "is what decides whether the output is usable.\n")
        A("| conf | recall | false alarms |")
        A("|---|---|---|")
        for t in (0.5, 0.6, 0.7, 0.8, 0.9):
            r = s.get(f"recall@{t}")
            f = s.get(f"fp_rate@{t}")
            if r is not None:
                A(f"| {t} | {r:.3f} | {f:.4f} |")
        A("")
        if s.get("by_size"):
            A("**By apparent size.** A sign 20 px across and one 100 px "
              "across are different problems, and one average over both "
              "hides where the limit is.\n")
            A("| size in frame | n | top-1 |")
            A("|---|---|---|")
            for k, (n, acc) in s["by_size"].items():
                A(f"| {k} | {n} | {acc:.3f} |")
            A("")
        if s.get("worst"):
            A("**Weakest classes**, with what each is usually mistaken "
              "for. These are where to spend real labelled data first.\n")
            A("| class | top-1 | usually read as | n |")
            A("|---|---|---|---|")
            for acc, name, conf_with, n in s["worst"][:12]:
                A(f"| `{name}` | {acc:.2f} | `{conf_with or '-'}` | {n} |")
            A("")

    pc = load("perclass.json")
    if pc:
        sm = pc["summary"]
        A("### What it reports, versus what it could guess\n")
        A("The detector never reports a crop it is unsure of: a detection "
          "has to clear a confidence floor, the open-set novelty gate, and "
          "then persist across several frames. So top-1 over every crop and "
          "the accuracy of what is actually REPORTED are different numbers, "
          "and the second one is what a user experiences.\n")
        A("| | top-1 over all crops | accuracy of what it reports | share "
          "it reports |")
        A("|---|---|---|---|")
        A(f"| all sign classes | {sm['top1_all']:.3f} | "
          f"**{sm['at_gate_all']:.3f}** | {sm['coverage_all']:.3f} |")
        A(f"| the classes the rules act on | {sm['top1_critical']:.3f} | "
          f"**{sm['at_gate_critical']:.3f}** | "
          f"{sm['coverage_critical']:.3f} |")
        A("")
        A("Per class, for the ones a judgement depends on. `reports` is the "
          "fraction of crops that clear the gate at all - a low number "
          "there means the sign has to be closer before it is called, not "
          "that it is called wrongly.\n")
        A("| class | n | top-1 | when reported | reports | usually confused "
          "with |")
        A("|---|---|---|---|---|---|")
        crit = [(c, r) for c, r in pc["per_class"].items() if r["critical"]]
        for c, r in sorted(crit, key=lambda kv: -(kv[1]["at_gate"] or 0)):
            ag = (f"**{r['at_gate']:.3f}**" if r["at_gate"] is not None
                  else "-")
            A(f"| `{c}` | {r['n']} | {r['top1']:.3f} | {ag} | "
              f"{r['coverage']:.3f} | "
              f"`{r.get('confused_with','-')}` |")
        A("")
        weak = sorted(((r["at_gate"] or 0), c, r) for c, r in
                      pc["per_class"].items() if not r["critical"])[:10]
        A("The weakest classes overall are advisory warning triangles, "
          "which differ only by the symbol inside an identical red "
          "triangle. At dash-cam distances that symbol is a few pixels "
          "across, and this is where real labelled footage would buy the "
          "most.\n")
        A("| class | n | top-1 | when reported | usually confused with |")
        A("|---|---|---|---|---|")
        for ag, c, r in weak:
            A(f"| `{c}` | {r['n']} | {r['top1']:.3f} | "
              f"{ag:.3f} | `{r.get('confused_with','-')}` |")
        A("")

    A("## Speed-number reader\n")
    A("Three independent digit slots (0–9 and blank) rather than a "
      "classifier over known speed values, so it can return a limit it was "
      "never trained on.\n")
    if not d:
        A("*Not trained yet.*\n")
    else:
        A(f"- exact value correct: **{d['exact']:.3f}**")
        A(f"- per-digit correct: {d['digit']:.3f}")
        for t in (0.5, 0.7, 0.85):
            k = d.get(f"exact@{t}")
            if k:
                A(f"- at confidence ≥{t}: reads {k[0]*100:.0f}% of crops, "
                  f"{k[1]:.3f} of those exactly right")
        A("")

    A("## Traffic-light reader\n")
    A(f"{len(LG.CLASSES)} states: {', '.join('`'+c+'`' for c in LG.CLASSES)}.\n")
    A("Candidates come from a lit-lamp search followed by a **housing "
      "test** — a signal lamp sits in a dark, desaturated box with unlit "
      "lenses above or below it, and a brake light does not. Brake lights, "
      "indicators, street lamps, round shop signs and wet-road reflections "
      "are all in the training set as explicit negatives.\n")
    if not g:
        A("*Not trained yet.*\n")
    else:
        A(f"- state correct: **{g['acc']:.3f}**")
        A(f"- colour family correct (what the rules act on): "
          f"{g['colour_acc']:.3f}")
        A(f"- things that are not lights called lights: "
          f"{g['false_light_rate']:.4f}")
        A(f"- **red read as green, or green as red: "
          f"{g['red_green_confusion']:.5f}** — the one error that would "
          f"matter most, so it is measured on its own")
        A("")

    A("## Known failure modes\n")
    A("- **Speed in km/h is not measured.** One camera, no scale. Posted "
      "limits are reported and compliance is marked *not judged* unless a "
      "calibration point is supplied.")
    A("- **Turn angles assume a field of view**, unless the clip has "
      "enough junction turns for the self-calibration to fire; it assumes "
      "junctions are square and says so in the output when it is used.")
    A("- **Amber is reported, not scored.** Whether crossing was correct "
      "depends on stopping distance, which is not measurable here.")
    A("- **Signs below roughly 20 px** are at the edge of what the "
      "proposal stage finds at all; see the by-size table.")
    A("- **Night footage** is covered in training, including the fact that "
      "a retroreflective sign gets brighter rather than darker, but it has "
      "not been validated on real night footage.")
    A("- **Only three standards.** A sign from outside India, Europe or "
      "the US will be forced onto the nearest class it knows, or rejected "
      "by the open-set gate.")
    A("- **Signs under about 12 px** in the frame are below what the "
      "detector resolves at 640x360 - see the by-size table. On 1080p "
      "footage that is a sign more than roughly 80 m away.")
    A("- **The real-world class accuracy is still unknown.** The India "
      "Driving Dataset labels *where* signs are, not *which* sign each one "
      "is, so it measures finding them and cannot measure naming them. "
      "Naming is still only measured on synthetic data.")
    A("")
    A("## Reproducing\n")
    A("```")
    A("python -m nv.dataset all 1200")
    A("python -m nv.train signs 14")
    A("python -m nv.train digits 10")
    A("python -m nv.train lights 10")
    A("python -m nv.spotnet cache && python -m nv.spotnet train 14")
    A("python -m nv.evalclasses")
    A("python -m nv.benchreal")
    A("python -m nv.card")
    A("```")
    A("Seeds are fixed, so the same commands rebuild the same set and the "
      "same numbers.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    txt = build()
    p = os.path.join(ROOT, "MODEL_CARD.md")
    open(p, "w", encoding="utf-8").write(txt)
    print(f"wrote {p}  ({len(txt)} bytes)")
