"""Exploratory equal-distance control, designed after seeing the primary panel."""
from argparse import ArgumentParser
import os
from pathlib import Path
import numpy as np
import motion

# Each 2 × 2 motif specifies [early block, late block] × temporal slot.
# A selects the high center and B the low center in the two-frame pulse.
MOTIFS = np.array([[[0,1],[0,1]],    # slot
                   [[0,0],[1,1]],    # block
                   [[0,1],[1,0]],    # interaction
                   [[0,0],[0,0]]])   # constant


def sequences():
    """Rotate motifs, then add two orders matched on the adjacent-frame histogram."""
    out = []
    rotations = [np.roll(MOTIFS, k, axis=0) for k in range(4)]
    balanced = [MOTIFS[[3,0,2,1]], MOTIFS[[3,1,2,0]]]
    for order in rotations + balanced:
        early, late = order.transpose(1,0,2)
        out.append(np.concatenate([early,late[::-1]]).ravel())
    return np.stack(out)


def movies():
    frames = motion.clip(25)[:2]
    return frames[sequences()]


def capture(directory):
    import measure
    from time import process_time
    start = process_time()
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model, processor = measure.load_model(directory)
    table = torch.tensor(motion.load()["order"])
    with torch.inference_mode():
        scores = []
        for frames in movies():
            x = processor(list(frames),return_tensors="pt").pixel_values
            scores.append(measure.readings(model, x, table)["logits"])
    print(len(scores)*4,"additional forwards, CPU seconds", round(process_time()-start,1))
    return np.stack(scores)


def load():
    with np.load(Path(__file__).with_name("matched.npz"),allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["sequences"], sequences())
        return archive["logits"]


def main():
    import measure
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path, help="Local hash-verified assets from measure.py")
    parser.add_argument("--write",type=Path,help="Record a fresh .npz at an unused path")
    args = parser.parse_args()
    measure.assets(args.assets)
    values = capture(args.assets)
    if args.write is not None:
        with args.write.open("xb") as f:
            np.savez_compressed(f, sequences=sequences(), logits=values)
    else:
        saved = load()
        print("Maximum logit difference",np.max(np.abs(values-saved)))
        np.testing.assert_allclose(values, saved, atol=.001, rtol=0)


if __name__ == "__main__":
    main()
