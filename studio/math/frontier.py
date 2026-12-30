"""When the target disappears · W49 · standard-library experiment (Python 3.10+).

python3 frontier.py --readout 0
python3 frontier.py --readout 1 --scale probability
python3 frontier.py --case main --world 0
python3 frontier.py --case eight --omit 5
python3 frontier.py --check

A family of constructed detectors, then an exploratory replay of paired
condition means from the W49 synthetic glyph experiment. No retraining.
"""

import argparse
import json
import math
from itertools import product
from pathlib import Path
from statistics import fmean

CASES = {
    "main": "16 units, original scenes, logits",
    "eight": "8 units, original scenes, logits",
    "sham": "16 units, two strangers, logits",
    "repeat": "16 units, fresh scenes with balanced shifts, logits",
    "scaled": "16 units, each target scaled by its logit SD",
    "scaled8": "8 units, each target scaled by its logit SD",
}
METRICS = ("d1", "d0", "dI", "H")
SCALES = ("logit", "probability", "decision")


def features(a, b, c):
    """Fixed hidden code for binary glyphs. The second feature fires on AB."""
    h = max(0, a + b - 1)
    return a - h, h, b, c


def score(a, b, c, weight, scale):
    """Use one readout knob. Presence is a strictly positive logit."""
    if not 0 <= weight <= 1 or scale not in SCALES:
        raise ValueError("Choose a readout between zero and one and a known score scale.")
    alone, joint, partner, _ = features(a, b, c)
    logit = 2 * (alone + weight * joint - weight * partner) - 1
    if scale == "probability":
        return 1 / (1 + math.exp(-logit))
    if scale == "decision":
        return int(logit > 0)
    return logit


def rectangle(weight, scale="logit"):
    """Read each row left to right, then take the difference between rows."""
    ac, ab, c, b = [score(a, x, 1 - x, weight, scale) for a in (1, 0) for x in (0, 1)]
    present, absent = ab - ac, b - c
    return (ac, ab, c, b), (present, absent, present - absent)


def contrasts(row):
    """Subtract chance pairing from never paired within the same glyph world."""
    never1, never0, chance1, chance0 = row
    d1, d0 = never1 - chance1, never0 - chance0
    return d1, d0, d1 - d0, d0 - 0.5 * d1


def forecast(values):
    """The width-16 forecast required both strict inequalities on means."""
    d1, _, _, h = values
    return d1 < 0 and h < 0


def summarize(rows, omit=None):
    """Average matched worlds equally, with an optional leave-one-out check."""
    if omit is not None and not 0 <= omit < len(rows):
        raise ValueError("Unknown world.")
    selected = [contrasts(row) for i, row in enumerate(rows) if i != omit]
    return tuple(map(fmean, zip(*selected, strict=True)))


def numbers(values):
    return "  ".join(f"{key} {x:+.5f}" for key, x in zip(METRICS, values, strict=True))


def replay(name, world=0, omit=None):
    data = RECORDS[name]
    rows = data["rows"]
    print(CASES[name])
    print(f"World {world}, D1 and D0 for never, then chance pairing")
    print(" ".join(f"{v:+.6f}" for v in rows[world]))
    print(numbers(contrasts(rows[world])))
    print("Mean over 12 paired worlds")
    result = summarize(rows)
    print(numbers(result))
    if name == "main":
        print("Width-16 forecast:", "met" if forecast(result) else "missed")
    print("Stored marginal 95% bootstrap intervals on all 12 worlds")
    for key, (_, low, high) in zip(METRICS, data["ci"], strict=True):
        print(f"{key:>2} [{low:+.5f}, {high:+.5f}]")
    print("Worlds meeting both signs:", sum(forecast(contrasts(r)) for r in rows), "of 12")
    print("Leave-one-out means meeting both:", sum(forecast(summarize(rows, i)) for i in range(12)), "of 12")
    if omit is not None:
        print(f"Sensitivity only, omitting world {omit}")
        print(numbers(summarize(rows, omit)))


def check():
    """Independent identities and archived aggregates. No expensive imports."""
    def require(ok, label):
        if not ok:
            raise ValueError(f"Check failed: {label}")

    for n in range(101):
        w = n / 100
        for a, b, c in product(range(2), repeat=3):
            z = features(a, b, c)
            require(sum(z[:2]) == a, "replacement readout recovers A")
            require(score(a, b, c, w, "decision") == a * (1 - b), "all eight decisions")
        _, (present, absent, interaction) = rectangle(w)
        require(abs(present + 2) < 1e-12, "fixed target-present effect")
        require(abs(absent + 2 * w) < 1e-12, "target-absent prediction")
        require(abs(interaction - 2 * (w - 1)) < 1e-12, "logit interaction")
        require(rectangle(w, "decision")[1] == (-1, 0, -1), "threshold masks differences")
    require(rectangle(1, "probability")[1][-1] < -0.2, "sigmoid induces an interaction")
    require(not forecast((-2, -1, -1, 0)), "equality is excluded")
    require(not forecast((1, 0, 1, -0.5)), "require d1 negative")
    require(set(RECORDS) == set(CASES), "case names")
    for name, data in RECORDS.items():
        rows = data["rows"]
        require(len(rows) == 12 and len(data["ci"]) == 4, name)
        means = summarize(rows)
        for value, (center, low, high) in zip(means, data["ci"], strict=True):
            require(abs(value - center) < 1e-7 and low < value < high, f"{name} mean")
        for i, row in enumerate(rows):
            alt = summarize(rows, i)
            omitted = contrasts(row)
            for x, y, z in zip(means, alt, omitted, strict=True):
                require(abs(12 * x - 11 * y - z) < 1e-10, "leave-one-out identity")
    main = RECORDS["main"]["rows"]
    require(sum(forecast(contrasts(row)) for row in main) == 3, "world signs")
    require(not any(forecast(summarize(main, i)) for i in range(12)), "leave-one-out signs")
    require(forecast(summarize(RECORDS["eight"]["rows"])), "width check")
    require(abs(summarize(RECORDS["sham"]["rows"])[2]) < 0.01, "two-stranger control")
    page = Path(__file__).with_suffix(".html")
    if page.is_file():
        payload = page.read_text(encoding="utf-8").split('<script id="records" type="application/json">')[1]
        require(json.loads(payload.split("</script>")[0]) == RECORDS, "page data")
    print("Passed 101 readout settings, 8 binary inputs, 6 archived comparisons and 72 omissions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--readout", type=float, default=0.5)
    parser.add_argument("--scale", choices=SCALES, default="logit")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--world", type=int, default=0, choices=range(12))
    parser.add_argument("--omit", type=int, choices=range(12))
    args = parser.parse_args()
    if args.check:
        check()
        return
    if args.case:
        replay(args.case, args.world, args.omit)
        return
    if not 0 <= args.readout <= 1:
        parser.error("--readout must be between zero and one")
    if args.omit is not None or args.world:
        parser.error("Choose --case before choosing a world.")
    (ac, ab, c, b), (d1, d0, inter) = rectangle(args.readout, args.scale)
    print(f"Readout {args.readout:g}, {args.scale}")
    print("                 C         B      B minus C")
    print(f"A present  {ac:+8.4f}  {ab:+8.4f}       {d1:+8.4f}")
    print(f"A absent   {c:+8.4f}  {b:+8.4f}       {d0:+8.4f}")
    print(f"Interaction {inter:+.4f}")


# Exploratory W49 synthetic replay. Each row is a world in seed order 0 to 11.
# Columns give D1, D0 under never pairing, then D1, D0 under chance pairing.
# Stored intervals are [mean, low, high] for d1, d0, dI and H, respectively.
# The original paired bootstrap used 4,000 draws and seed 0. This program
# recomputes means and omissions, not interval endpoints or model fits.
RECORDS = json.loads(r"""{
  "main": {
    "rows": [
      [-6.892681851, -3.586468387, 0.030641117, 0.218193763],
      [-6.791366937, -2.969838882, 0.245005609, -0.179986958],
      [-6.65961063, -2.790722579, -0.145683277, 0.116656354],
      [-6.47144866, -2.869014287, 0.144849032, -0.240527942],
      [-6.277450182, -3.249270871, 0.009120101, -0.016900424],
      [-6.498461381, -3.039982853, -0.157314761, 0.388042218],
      [-6.641652545, -2.86268132, 0.00143496, 0.269656074],
      [-6.627501672, -3.022179889, -0.211046073, 0.079724542],
      [-6.397628276, -2.791197844, 0.054365448, -0.156888238],
      [-6.78185258, -3.240556578, -0.040365068, -0.065734642],
      [-6.589737501, -2.946572588, 0.133054421, -0.011061994],
      [-6.066516474, -2.800187974, 0.186119378, 0.081178723]
    ],
    "ci": [
      [-6.5788408, -6.7130503, -6.4492285],
      [-3.0542521, -3.2540768, -2.880761],
      [-3.5245887, -3.7368612, -3.3079291],
      [0.2351683, 0.0330182, 0.4165951]
    ]
  },
  "eight": {
    "rows": [
      [-6.523784862, -3.554300056, -0.114742608, -0.003171135],
      [-6.690786726, -3.737646323, 0.012241312, 0.064372013],
      [-6.979933797, -3.694482146, -0.224891997, -0.150033351],
      [-6.710471942, -3.271067008, -0.056935173, 0.198052414],
      [-6.630138982, -3.762433619, 0.015972473, 0.161658216],
      [-6.399612465, -3.451716324, -0.067038775, -0.205415398],
      [-6.56306181, -3.704678059, 0.155591477, 0.117491951],
      [-6.776448219, -3.487275604, -0.089063314, -0.119934684],
      [-6.560466727, -3.267327787, -0.085817991, 0.041674923],
      [-6.814350722, -3.483771547, 0.006006451, 0.108791199],
      [-6.357366107, -3.221463815, 0.137740249, -0.297689802],
      [-6.736512583, -2.83606643, -0.14970932, 0.134497044]
    ],
    "ci": [
      [-6.6068573, -6.6858011, -6.5232207],
      [-3.4602102, -3.6264887, -3.2919709],
      [-3.1466471, -3.2935081, -3.0015751],
      [-0.1567815, -0.3065154, -0.0016189]
    ]
  },
  "sham": {
    "rows": [
      [0.006749002, 0.013112574, 0.032965142, 0.031780768],
      [0.020352267, 2.4722e-05, 0.04660706, 0.000918065],
      [0.004609692, -0.027318342, -0.037354762, -0.023695394],
      [-0.065944583, -0.056304048, -0.025616427, 0.012063498],
      [-0.0083811, -0.017498817, 0.022511195, -0.053190597],
      [-0.065727291, -0.045060386, -0.071806911, -0.065802917],
      [0.045408222, 0.018882979, 0.027346615, 0.022850763],
      [-0.064259618, -0.053184072, -0.090131754, -0.026266817],
      [0.057243664, 0.020505498, 0.011988367, -0.040088659],
      [0.016771493, -0.03946294, 0.068887415, 0.05342299],
      [0.07593526, 0.061880079, 0.118765865, 0.037596951],
      [0.037677701, -0.052468841, 0.025974734, -0.026690106]
    ],
    "ci": [
      [-0.0058085, -0.0238156, 0.0133666],
      [-0.0083158, -0.0317215, 0.0142644],
      [0.0025074, -0.0212705, 0.0237579],
      [-0.0054116, -0.0261078, 0.0159574]
    ]
  },
  "repeat": {
    "rows": [
      [-6.841802165, -3.507584818, 0.026781639, 0.231761922],
      [-6.927859173, -3.009364255, 0.166847995, -0.123326577],
      [-6.698340451, -2.823263695, -0.166104714, 0.07144504],
      [-6.569699318, -2.975112849, 0.128181451, -0.299465855],
      [-6.223883091, -3.215820683, -0.017489267, -0.000887484],
      [-6.419916462, -2.996944839, -0.13459092, 0.3619135],
      [-6.658720229, -2.808433625, -0.063095062, 0.205574581],
      [-6.545152353, -2.941222712, -0.155833202, 0.152016619],
      [-6.465804744, -2.872828192, -0.036159996, -0.175482292],
      [-6.837261501, -3.214504741, -0.115452449, -0.076736079],
      [-6.575774928, -2.922573119, 0.117606813, 0.032643773],
      [-6.199107377, -2.81798329, 0.150461371, 0.143998845]
    ],
    "ci": [
      [-6.5720396, -6.7132557, -6.4360532],
      [-3.0524244, -3.2278628, -2.9047521],
      [-3.5196152, -3.7303926, -3.305699],
      [0.2335954, 0.0498766, 0.4011278]
    ]
  },
  "scaled": {
    "rows": [
      [-0.711006471, -0.371467677, 0.002443844, 0.022201818],
      [-0.667647583, -0.290248592, 0.023600576, -0.015286885],
      [-0.660152023, -0.280203452, -0.015642266, 0.01032243],
      [-0.641993097, -0.286271375, 0.0152032, -0.024761143],
      [-0.668443895, -0.346390629, 0.001399511, -0.001815554],
      [-0.663683703, -0.31310713, -0.017455106, 0.039116119],
      [-0.675493647, -0.286807403, 0.000397845, 0.027642062],
      [-0.679495188, -0.311670284, -0.022023757, 0.009656902],
      [-0.661172703, -0.288185217, 0.005961047, -0.016918038],
      [-0.685152716, -0.324156615, -0.007148288, -0.004342122],
      [-0.682922693, -0.307654615, 0.011221007, -0.001659581],
      [-0.60253381, -0.27832344, 0.017589814, 0.009110775]
    ],
    "ci": [
      [-0.6679371, -0.6815639, -0.6545536],
      [-0.3114794, -0.3337219, -0.2918206],
      [-0.3564576, -0.3761083, -0.3358612],
      [0.0224891, 0.0021176, 0.0409455]
    ]
  },
  "scaled8": {
    "rows": [
      [-0.661334442, -0.361371897, -0.012177025, -0.000633031],
      [-0.671407738, -0.370682416, 0.001813473, 0.00808392],
      [-0.717189477, -0.373164845, -0.022548499, -0.015489218],
      [-0.672507878, -0.328683544, -0.00485381, 0.019079563],
      [-0.718375063, -0.408650413, 0.001203467, 0.016862742],
      [-0.653765705, -0.351247649, -0.006199073, -0.023698355],
      [-0.675522383, -0.380257899, 0.014851728, 0.013032034],
      [-0.694556039, -0.355957548, -0.009110173, -0.013159045],
      [-0.668977405, -0.326624397, -0.009219934, 0.004892034],
      [-0.689570668, -0.354245965, 0.00126488, 0.011257783],
      [-0.662879452, -0.332204406, 0.011776249, -0.029121309],
      [-0.671691738, -0.28353233, -0.014877493, 0.014015632]
    ],
    "ci": [
      [-0.6758085, -0.6875737, -0.6645698],
      [-0.3526455, -0.3726463, -0.3342391],
      [-0.323163, -0.3376144, -0.308878],
      [-0.0147413, -0.0308633, 0.001145]
    ]
  }
}""")


if __name__ == "__main__":
    main()
