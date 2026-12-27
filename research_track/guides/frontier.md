# Released J++ and NLA experiments

The [checkpoint worksheets](../checkpoints/README.md) provide executable studies for the [two J++ donors](../checkpoints/jpp.md), [single-site NLA](../checkpoints/single_site.md) and [multilayer actor](../checkpoints/multisite.md). Start with a matched comparison on released data before allocating a GPU.

Start with the [CPU lens and verbalizer labs](../labs/README.md). Here you can audit published outputs and replot figures on a CPU. Running any donor, reader or training recipe is a separate optional experiment. Each pairs a method to a specific donor model, activation convention, code revision and evaluation. Use an isolated environment, pin source and model revisions before running and check your memory budget with one example. The estimates below describe weights or stored maps. Temporary tensors and runtime allocations add to them.

| Experiment | Donor and reader | Smallest useful result |
|---|---|---|
| J++ readout | Qwen3.5-9B with its matching J++ map | Rank a known intermediate token at a fixed layer |
| J++ demonstration | Qwen3.6-27B with the released 27B map | Check how filtering and layer selection change recall |
| Single-site NLA | Qwen2.5-7B-Instruct with the L20 actor and reconstructor | Identify which donor activation mentioned a color and measure the reconstruction |
| Multisite NLA | Qwen3-8B with the corresponding trained recipe | Compare the variants using released CPU figure data |

## Released J++ maps

The [J++ project](https://github.com/safety-research/jpp_lens/tree/d7efc0d) has a tiny-model CPU test suite under the Python 3.12 `cpu` and `dev` extras. Its default GPU example loads Qwen3.6-27B (about 54 GB for BF16 weights) plus the matching lens. The [released files](https://huggingface.co/koayon/jpp-lenses) include a Qwen3.5-9B map at `qwen3.5-9b/lens.pt`. That option has about 18 GB of BF16 weights plus a 2.1 GB map file, so a 24 GB card may need sequential capture and map application. File size and resident memory differ.

Start with a fixed layer and token position and a two-hop question. For example, “The number of sides on the shape of an ordinary stop sign is…” separates a shape word from the final numerical answer. Save the base continuation, preselect acceptable token IDs and variants and rank over the full vocabulary. Ask which transforms preserve the rank. Record the map's layer convention before comparing it to the [authors' seven-layer readout](lenses.md#j-plus-plus). Reproduce the filter with the same mask on every reader, then remove it as a control. Generate your own correctness mask if moving from 27B to 9B. Quantization is another experimental condition.

## Single-site activation verbalization

For [May's NLA paper](https://transformer-circuits.pub/2026/nla/), the authors published a [Qwen2.5-7B-Instruct actor](https://huggingface.co/kitft/nla-qwen2.5-7b-L20-av) and [reconstructor](https://huggingface.co/kitft/nla-qwen2.5-7b-L20-ar). Use the matching checkpoints and [injection format](https://github.com/kitft/nla-inference/tree/38b802a). They are application models for reading and reconstructing activations. Load sequentially to measure peak memory for each stage.

1. Capture the final-token states from two prompts that differ only in color, e.g. “The triangle is blue. The color of the triangle is” and the identical red variant. The capture has width 3584. Inspect the hook convention. The author quickstart uses `hidden_states[20]`, while the model card describes the output of block 20. When embeddings occupy tuple index zero and blocks are indexed from zero, the output of block 20 is tuple index 21. Compare against an explicit block hook and report both sites if they differ.
2. Make the verbalizer read each vector under the same template and injection scaling. A server that caches by token IDs can confuse different injected embeddings. Check the authors' settings and check that donor reassignment can change the description. Shuffle the descriptions and ask a scorer to match them to the two scenes.
3. Apply the reconstructor and its separate value head to those descriptions. Report reconstruction and blind identification separately. Try paraphrases that preserve the color and one edit that replaces it. Ask which changes move the reconstructed activation and the donor's logits in the expected direction.

## Multisite natural language autoencoders

Compare [Evaluating and Improving Natural Language Autoencoders](https://arxiv.org/abs/2611.19507) with the [December follow-up](https://transformer-circuits.pub/2026/december-update/index.html). Start with the follow-up's [released figure data](https://github.com/safety-research/nla-release/tree/48a597e).

1. For **hint detection**, compare the single-site baseline, multilayer input and attention pooling at RL step 500 on the same items. Keep the release's run labels. Its [manifest](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/eval/checkpoints.json#L240-L249) conflicts with the README about the third baseline seed.
2. For **claim accuracy**, the multilayer run at step 500 is missing. Compare the baseline and pooling at that step, then add pooling's supervised continuation. The [worksheet](../checkpoints/multisite.md) uses 984 documents common to all three. Which two rows tell you how much the score changed during supervised training?

<details>
<summary>Trace the parent checkpoint</summary>

Compare attention pooling at step 500 with its supervised continuation on those same documents.
The single-site baseline has a different input and training history. To ask how much credit
supervision deserves, you would also need the same parent trained for 50 more steps without it.

</details>

To replot, use the figure instructions from a pinned revision in a fresh environment. Expect 16 figures. Check their numbers against the released references, since a script can exit successfully despite a mismatch. Replotting tests the figure pipeline. New inference is a separate experiment.

The recipes use Qwen3-8B at Hub revision `b968826d9c46dd6066d109eabc6255188de91218`. An independently trained pair or the May Qwen2.5 reader gives a different comparison. For new inference, match the number of input activations to the recipe. The baseline uses 1, the multilayer variant 28 and attention pooling and the supervised continuation 29. Use the export, injection and evaluation conventions from the same source revision. The original sampled training tables remain unavailable. A rebuilt training set with new warm-start targets tests a recipe-level replication. Full training is beyond the CPU guide.

Report one convincing but incorrect description alongside the best case. For a proposed monitor, compare it with a context-only reader and score false positives on examples where the cue is absent. See [the monitoring audit](monitoring.md).
