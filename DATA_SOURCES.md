# Where the training data came from

Three kinds of data went into these models, and they carry different
obligations. **None of the source imagery is redistributed in this
package** — only the learned weights, which are a few hundred kilobytes of
numbers. That distinction matters for the first entry below.

## 1. Drawn in code (no third-party data)

The 72 sign classes are rendered from the published standards — IRC:67 /
MoRTH for India, the Vienna Convention annex for Europe, MUTCD for the
United States. The code that draws them is `nv/signgen.py` and
`nv/glyphs.py`. Nothing was copied from any image corpus. This is the
majority of the classifier's training set and the whole of its class
vocabulary.

## 2. The project's own assets

The 14 sign textures in `02_BeamNG_Mod/levels/seawoods/art/signs/` are part
of the Neo DriveSim project itself. They are used as sign faces so that the
Seawoods drive is trained on exactly the textures it renders.

## 3. Third-party datasets

Fetched to this build machine, used for training, **not** included in the
package.

| source | what it gave | licence |
|---|---|---|
| [AbhayVAshokan/Traffic-Sign-Detection-Dataset](https://github.com/AbhayVAshokan/Traffic-Sign-Detection-Dataset) | 7,937 real Indian road frames with sign boxes — the detector's training set, plus real backgrounds and real negatives | **No licence file.** States it is "extracted from Indian driving dataset" |
| [DanielHfnr/Carla-Object-Detection-Dataset](https://github.com/DanielHfnr/Carla-Object-Detection-Dataset) | 1,028 game-engine frames; 2,643 traffic-light boxes | MIT (© 2019 Daniel) |
| [ShehsaathVS/Custom-Multitask-Indian-Road-Dataset](https://github.com/ShehsaathVS/Custom-Multitask-Indian-Road-Dataset) | 316 Indian road frames, background variety | No licence file; asks to be cited |
| [datacluster-labs/Indian-Traffic-Sign-Image-Dataset](https://github.com/datacluster-labs/Indian-Traffic-Sign-Image-Dataset) | 17 sample frames (it is a teaser for a paid set) | Sample images only |

Not reachable from the build machine, so unused: the Zenodo record, the TUM
LMT dataset page. Reachable but with no imagery: `Hemu-29` (code only),
`elcabral` (driver telemetry only), `GoodarzMehr/SimBEV`.

## The one thing to actually check

The Indian frames trace back to the **India Driving Dataset (IDD)** from
IIIT Hyderabad. IDD is distributed under its own agreement, for research
use, via registration on its site. The GitHub repository above carries no
licence of its own and does not restate those terms.

For a school or college project this is ordinary academic use and is
very unlikely to be a problem. But if Neo DriveSim is ever published,
submitted to a competition with redistribution terms, or used
commercially, the honest position is that **the detector's weights are
derived from IDD imagery**, and you should read IDD's own terms before
doing any of that — or retrain the detector on footage you record
yourself, which `nv/finetune.py` and `nv/spotnet.py` both support.

Nothing else in the project has this constraint. The classifier's sign
vocabulary is drawn from standards, and the CARLA data is MIT.
