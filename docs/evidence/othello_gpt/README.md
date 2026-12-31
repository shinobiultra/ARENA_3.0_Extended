# Othello-GPT report from 4 September 2026

[The saved CUDA run](verification_report.json) checked legal moves and a linear board-state probe on 64 games, 59 positions each. Its `git_commit` identifies the source used for the run, `fa4ee06347b5886af03de4027ba8fdfe4ed799d8`. The next commit, `2cd40ca68cd585efdf99a704e211125e69d816d1`, recorded the result.

[The original generator](verify_othello_gpt_report.py) depends on the utilities, local game files, probe and report helper from that source revision. The current lesson loads its data separately and the helper has since been retired. Running the generator in the current checkout will fail.

## Inspect the original inputs offline

From a checkout with the September history, compare the three hashes below with [the artifact lock](artifacts.lock.yml). The report’s `report_inputs.files` lists all nine paths and hashes. These commands read Git objects without checking out files, downloading weights or running the model.

```bash
(
    set -eo pipefail
    source_commit=fa4ee06347b5886af03de4027ba8fdfe4ed799d8
    section=chapter1_transformer_interp/exercises/part53_othellogpt
    for asset in board_seqs_id_small.npy board_seqs_square_small.npy main_linear_probe.pth
    do
        printf '%s  ' "$asset"
        git --no-lazy-fetch cat-file blob "$source_commit:$section/$asset" | sha256sum
    done
)
```

## Repeating the measurement

A new measurement needs a separate checkout at `fa4ee06347b5886af03de4027ba8fdfe4ed799d8`. Use that revision’s Python 3.14 environment and CUDA dependencies, plus the cached `synthetic_model.pth` from `NeelNanda/Othello-GPT-Transformer-Lens` revision `905ca1a68b9f7dff77adc56af1962e5f6fcac274`. In that checkout, `HF_HUB_OFFLINE=1 uv run --offline --locked python docs/evidence/othello_gpt/verify_othello_gpt_report.py` writes a new `verification_report.json` alongside the generator. Keep it separate from the September report, including when a check fails.
