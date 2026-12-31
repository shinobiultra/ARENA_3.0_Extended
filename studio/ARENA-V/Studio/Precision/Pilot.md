# Can the unedited control change an intervention's sign?

**15 minutes · optional hardware pilot.** Start with [the budget lab](README.md) and [the final CLIP image block](../Microscope/README.md). In a large run you may want to cache one unedited score and reuse it for every intervention. Forecast whether that shortcut will preserve the measured signs of tiny effects. Will a faster dtype change which site you select?

## Make a small measurement

Run these commands from `Studio/Precision` in separate processes with the [standard environment](../requirements.txt). The default path is offline, CPU, one thread. Keep the two sibling folders Microscope and Vision in place. [Prepare the CLIP block](../Microscope/README.md#prepare-the-block) from a local checkpoint before running the pilot. Without it, you can still run the synthetic checks with `python test_pilot.py`.

```bash
python pilot.py
python test_pilot.py
```

For the optional CUDA path, install a PyTorch build compatible with your GPU and driver. Check the [tiny CUDA profile](README.md#a-practical-cuda-cycle-for-a-24-gb-laptop) first. Use the same two scenes for all four runs. Save the JSON printed by each command with the experiment log.

```bash
python pilot.py --device cuda:0 --dtype fp32 --chunk 1 --repeats 10
python pilot.py --device cuda:0 --dtype fp32 --chunk 5 --repeats 10
python pilot.py --device cuda:0 --dtype bf16 --chunk 5 --repeats 10
python pilot.py --device cuda:0 --dtype bf16 --chunk 17 --repeats 10
```

A chunk of 17 packs 17, 17 and 16 single-site edits per scene in three forwards. Every group includes one extra, unedited member per scene. There is also one unedited forward on its own. Use `--scenes 8` to cover the full teaching panel after checking the first two. Each trial changes **one** row. Increasing the chunk changes the packing and memory cost while leaving the scientific question fixed.

## Read the numbers

The recipient sees a wrong printed label. The donor has a blank band in its place. The first two comparisons are coffee against cat, then cat against rocket. Each scalar is a correct-minus-foil logit margin averaged over templates. The reference uses CPU FP32 and the projected-donor implementation from [Microscope](../Microscope/block.py). It is a numerical reference on stored inputs. The measured path replaces the raw residual at one site and recomputes the block. The probe is built once in FP32 before casting. It always uses the same cyclic foil, even for one scene.

For a patched margin $p$, its unedited batch companion $b$, and the separately computed unedited score $a$, compare $p-b$ with $p-a$. The second minus the first equals $b-a$. The outputs are promoted to float64 before subtraction. If the measured shift $|b-a|$ is smaller than $|p-b|$, a strict sign reversal or tie is impossible for that pair. **Can this protect a previously unseen input?**

- `max_unedited_batch_shift` is the largest observed magnitude of $b-a$. The calls share the input, weights and dtype. Changing tensor shape may change kernel and reduction choices.
- `signs_changed_by_baseline` compares the two methods of subtraction. `sign_changes_including_zeros` and `separate_baseline_sign_changes` instead compare each result to the CPU reference. Signs take three values, negative, zero and positive. Strict flips exclude ties.
- A strong reference site has absolute effect strictly above .25 logits in the reference calculation. The report separately counts changes in signs on that fixed subset and changes in subset membership. The largest absolute effect wins within each scene, with ties broken by the first site. Site 0 is CLS. Sites 1 through 49 follow the spatial grid in row order.

<details><summary>Open after predicting · one CPU result</summary>

On Linux with PyTorch 2.16.0+cpu, two scenes and chunks of five, every reference effect was nonzero. These are counts out of 100 sites except for the maximum error in logits.

| Tensor dtype | Max effect error with batch control | Strict flips | Zero effects | Sign differences from FP32 with batch control | With separate control | Sign changes from switching controls |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | .00000477 | 0 | 0 | 0 | 0 | 0 |
| FP16 | .00686 | 16 | 8 | 24 | 18 | 12 |
| BF16 | .06811 | 22 | 32 | 54 | 63 | 26 |

The BF16 unedited score moved by at most .0078125 logits. Switching only the control changed 26 sign labels. Yet all six strong reference effects kept their signs with the batch control. The winners stayed at sites 39 and 38 for all three dtypes. FP16 had *fewer* sign disagreements with separate controls, while BF16 had more. Do not select the baseline retrospectively. Reproduce the exact procedure for a reported result. For a new study, freeze a minimum meaningful effect and flag unstable decisions before scaling.

This uses a smaller panel and a different computation than [the 400-site rounding exercise](../Microscope/Rounding.md), which also changes the arithmetic used to build the text probe. The CUDA path has not been tested here. A laptop result can differ.

</details>

## Size the next run

The packed input holds $B(k+1)50\cdot768$ scalars at maximum group size $k$. With two scenes and five edits in FP32 this is 1,843,200 bytes. Predict the BF16 size at $k=17$. Check `largest_group_input_bytes`, then compare against observed CUDA peaks. Shorter final chunks and different projection workspaces can complicate a linear extrapolation.

CUDA values from [the profiler](budget_tools.py) are in bytes. Its baseline includes resident parameters, selected states and the probe after one warm-up. `peak_above_baseline` is extra peak allocated memory. `peak_reserved` includes allocator caching. Do not sum reserved and allocated. Timing brackets repeated sweeps with device synchronization and includes Python overhead. Loading, memory transfer to the device, reference scoring and the final diagnostic pass are outside the timed region. The CPU path reports wall time and input bytes only.

**Exit ticket.** Give the smallest tested chunk that meets your scientific criterion, the fastest acceptable chunk and one reason a single final block cannot establish that a full VLM fits on a 24 GB laptop. Price the vision frontend, decoder, sequence length, hooks, gradients if needed and any retained donor cache separately. Recheck with the actual workload before increasing batch size.
