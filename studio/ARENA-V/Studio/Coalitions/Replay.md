# Audit and repeat the last-block experiment

## What an offline copy can verify

Use the main [Studio environment](../requirements.txt) and run these commands from this directory. Keep normal Python assertions on. The analysis promotes scores to float64 before subtraction. This matters when comparing thousands of differences to an identity computed from just two endpoint scores.

```bash
python test_game.py
python gates.py
python analysis_game.py
```

- [Assignment](assigned.csv) gives test-independent photo IDs, file hashes, species (0 for cat), integer breed, rank and panel. Ranks here describe a new draw within the original trainval archive after excluding the two earlier practice subjects by **file ID**. Different file hashes cannot exclude repeated animals.
- Each NPZ contains identifiers, source image hashes, the job configuration and four measured fields. Read [practice](smoke.npz), [discovery](fit.npz) and [evaluation](hold.npz) with `read('smoke')`, `read('fit')` and `read('hold')` from [gates.py](gates.py). `scores` is [photo, display, mask, observer] in FP32, with the caption score before the supervised observer. Lower strip first. Only the lower strip is used at discovery. Mask zero is all DOG. Mask 8,191 is all CAT. Bit 12 refers to the incoming residual.
- `reference` keeps independent scores from two actual inputs and an actual mixed forward call at mask 5,541. For this mask the CAT run supplies the residual and heads 0, 2, 5, 7, 8 and 10. The hook changes the output of the last attention projection, leaving the genuine MLP and all later layers active. A separate distance computation checks the affine observer. `checks` gives the six absolute errors before final storage rounding, followed by the linear diagnostic. The latter is the maximum over all masks of the difference between a direct unnormalized pre-MLP linear score and a reconstruction from an intercept and the 13 increments in `linear`. That scorer uses the final image projection applied directly to the residual, without layer norm, the MLP or unit normalization. It is an arithmetic control.
- The slopes can reproduce an additive game through the origin. They cannot reconstruct all pre-MLP activations or retest direct agreement by themselves. Full activations, all attention maps and raw photographs are excluded. The three end-to-end references do not provide a uniform bound on the other 8,189 masks.
- The program checks [the head decision](choice.json), [the group decision](decisions.json), practice and evaluation provenance, archived display order, assignment, shape, precision and held results. Both decisions belong to the supplied data. Replay on a different platform may change a score byte hash. A protocol file edited even for typography will also fail an identity check. Keep an unmodified copy.

## Optional new forward passes

Use the [Pets replay guide](../Pets/Replay.md) to prepare the original archives, two practice examples, full test roster and optional dependencies. Their creator and use terms are identified there. Use the same input paths for all three calls. This experiment needs only [CLIP B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) and the existing [observer](../Crossed/heads.npz). Use the included observations for the worksheets. Keep the underlying assets local and consult their original terms. There is no model download in these worksheets.

A Linux example follows, from this directory. `work` is the prepared Pets replay directory and `models` has a `clip` subdirectory. [The asset manifest](assets.sha256) was taken from the local checkpoint directory at report time. Use just those six files, with no alternate weight files present. The recorder itself verifies the named binary digest and software and protocol hashes. It reads the local tokenizer and processor. The original job receipts did not hash those auxiliary files on every row.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work="$PWD/../../pet-rerun"
models="$PWD/../../models"
dest="$PWD/../../coalition-rerun"
sha256sum --check --quiet <(sed "s|  |  $models/clip/|" assets.sha256)
python allocation.py "$work" "$dest"
python sweep.py --root "$work" --models "$models" --out "$dest" --panel smoke
python sweep.py --root "$work" --models "$models" --out "$dest" --panel fit
python gates.py "$dest"
python - "$dest" <<'PY'
from pathlib import Path
import sys,json
from analysis_game import discover,read
path=Path(sys.argv[1])
with (path/'decisions.json').open('x') as f:
    json.dump(discover(read('fit',path)),f,indent=2)
PY
python sweep.py --root "$work" --models "$models" --out "$dest" --panel hold
```

To analyze the new measurements, use a separate copy of the Studio folder with its own Coalitions directory. Place only the newly produced `assigned.csv`, `smoke.npz`, `fit.npz`, `hold.npz`, `choice.json` and `decisions.json` into that copy and repeat the three offline checks there. Compare every difference before drawing conclusions. Using the newly fitted winner tests the procedure. Separately keeping the original head tests the transfer of a choice.

The measured forward passes ran one numerical CPU thread, software versions in the tapes. Rescoring the supplied arrays requires no GPU. Budget several GB for the full rerun, including the original archives and CLIP, and allow for CPU contention. Each row resume assumes unmodified files in the same output directory. Recreate that directory on any suspicion of a stale recording. For a CUDA study, treat any change to dtype, attention kernel, tile size, input processor or precision flags as a new implementation. Recheck all three endpoints and the exact code path before measuring.
