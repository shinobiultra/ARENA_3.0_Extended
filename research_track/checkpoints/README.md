# Try a released checkpoint

A model finishes a two-hop question with the correct number. Did it make the intermediate concept accessible before the answer? A verbalizer says a triangle is blue. Did the injected vector determine that answer? Choose **one** paired comparison. Write what would change your mind, then turn to the worked method.

| Practice week | First prediction | Method and control |
|---|---|---|
| W27–28 | Where will the intermediate token rank? | [J++ and logit lenses](jpp.md), with the same vocabulary and seven fixed layers on each donor |
| W31–32 | Does changing only the color shift the explanation? | [One-site NLA](single_site.md), with a neutral vector and replay after reconstruction |
| W33–35 | Is one activation enough? | [Multiple sites](multisite.md), matched paper results and a separate 28-site donor swap |
| W46–48 | Does the nearest token describe this patch? | [LatentLens](latentlens.md), same-image background and matched object changes |
| W47–48 | Can a misleading report overturn a correct answer? | [Three languages and two answer orders](red_worlds.md), cue twins and visual siblings |

## Start without weights

The [reproduction of published figures](multisite.md) runs on a CPU. It compares all ten numerical receipts with the authors’ references. The inference exercises use released weights with the particular controls described here. A clean run tests those comparisons. It does not reproduce an entire paper’s data generation, training, human annotations or original judge evaluations.

The reader can open every worksheet without loading PyTorch. Start from the repository root in the full research environment to run the optional model checks. Newer models require the corresponding Transformers implementations. The runners were developed with PyTorch 2.15.0, Transformers 5.27.1, Accelerate 1.16.0 and safetensors 0.8.0. Use the same environments and model revisions for paired runs.

```bash
uv run --offline --no-sync python -m pytest -q research_track/checkpoints
uv run --offline --no-sync python -m research_track.checkpoints.stage jpp --plan
```

## Stage only your experiment

Choose from `jpp` (21.4 GB), `jpp27` (62.2 GB), `single-site` (41.4 GB), `multilayer` (32.8 GB), `red-worlds` (16.6 GB) or `latentlens` (46.2 GB, including the same visual donor). These are approximate disk sizes. VRAM depends on dtype, temporary activations and what stays resident. The 27B donor alone needs more than 55 GB in BF16. Start with one prompt. A 40 GB device cannot hold that donor.

The [manifest](snapshots.json) lists the exact public revisions, names, byte counts and available SHA-256 digests for large files. Inspect the relevant model cards and licenses. No weights or third-party evaluation sets are distributed here. Use one persistent cache for both download and inference. For example, from a shell in the full project environment, run

```bash
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
uv run --no-sync python -m research_track.checkpoints.stage jpp --fetch
export HF_HUB_OFFLINE=1
uv run --offline --no-sync python -m research_track.checkpoints.stage jpp
```

The first command with `--fetch` stages files anonymously. Without it the checker reads local files only. If you choose a custom cache, set `HF_HUB_CACHE` for the whole session. The checker prints one snapshot directory per component. Use those paths in the linked worksheets. The J++ evaluation also needs the pinned upstream code and six data files. Verify any downloaded code before importing it.

## Reproduce the six comparisons together

The optional batch needs all 11 components (203.96 GB before cache reuse), the [pinned J++ source](jpp.md), Bash, uv and the full Python environment. Run it inside an existing allocation with one 80 GB BF16 GPU, or with four such GPUs if the scheduler assigns a complete node. Set `CUDA_VISIBLE_DEVICES` to the assigned devices. Keep the same cache as in the staging step. The script runs offline, refuses to overwrite an existing output directory and submits no jobs.

The script reads J++ questions from `data/jlens/evaluations` under the pinned source tree. If your six `lens-eval-*.json` files are staged separately, add their directory as a third argument to `suite.sh`. Set `PYTHON` to the model environment’s interpreter if it lives outside `.venv`, and put `uv` on the batch job’s path. The loaders use the built-in operators so a clean worker can start without downloading optional Hub kernels.

```bash
uv run --offline --no-sync python -m research_track.checkpoints.stage jpp jpp27 single-site multilayer latentlens --plan
bash research_track/checkpoints/suite.sh /tmp/arena-evidence "$jpp_source"
uv run --offline --no-sync python -m research_track.checkpoints.audit /tmp/arena-evidence
```

The batch covers both J++ donors, one-site reconstruction and replay, four seeds with the 28-site actor, all eight LatentLens bank layers and 3,240 visual trials. Each study writes its own output. A failed process leaves the others running. The audit checks the recorded revisions and recomputes summaries from the saved model outputs without loading weights. Exit code 0 means the saved records passed, 1 means evidence is incomplete and 2 means at least one check failed. A successful audit cannot establish that an interpretation is correct or substitute for an independent run. Keep the single-site blind packet separate from the key until the human ratings are saved. Review environment files and paths before sharing them.

The batch runs the verifier after recording the computation exit, including when a study failed. Read `audit.json` for the six independent verdicts and `audit.log` if the verifier itself encountered an error. Check the scheduler's final state separately. The last command above repeats verification on a saved directory. It also works for an older run that recorded the same evidence without calling the verifier.

By default the source digests must match the checkout running the verifier. The verifier compares eleven source digests, the issued comparison names and the start and exit records. For J++ it checks the ordered 93-prompt panel and vocabulary mask, including the nine prompts without a scoreable intermediate. For LatentLens it regenerates the 36 patch locations and their controls before checking all nine query layers. The verifier can detect contradictory records. It cannot authenticate the original forward pass from a summary alone.

When replaying a run with a newer verifier, set `ORIGINAL_SOURCE` to a trusted archive of the source tree used for the run, with `research_track/` at its root. Run this command from the newer checkout. Only the eleven source hashes come from the archive. The verifier applies the current checks to every result. For example, an old report that credited the first of two contradictory color explanations will fail the new check. Keep its original strings and scores intact.

```bash
uv run --offline --no-sync python -m research_track.checkpoints.audit /tmp/arena-evidence --source-root "$ORIGINAL_SOURCE"
```

Keep the full output directory for replay, including the 60 red-scene PNGs. The verifier checks each image against the pixel digest in its filename. It checks the actor and donor prompts, the stopping point for each generated description, repeated token and bank-row identities, and the ordering of retrieved neighbors.

In the job summary, `staged_file_receipts` counts the individual file records checked against the manifest. The batch above writes 129 of them in `verified`. An older launcher that saved only the eleven snapshot paths reports zero. In that case the audit confirms the recorded revisions and cannot confirm the individual file checks. A successful lane can still be inspected when a different lane fails or the job is incomplete.

## Report what happened

Save the exact prompt, positions, units and exclusions before looking at outcomes. Report invalid answers, coverage and paired differences as well as successes. Keep all outcomes from one world together. For every reader, give a case where its interpretation fails and explain what the comparison leaves unresolved.

Return to the [research guides](../guides/README.md) or [mathematics workshops](../guides/math_studio.md).
