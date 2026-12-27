# LatentLens on matched scenes with the released Qwen bank

Does a retrieved shape name follow the changed red object, or show up just as often in a background patch? Compare the five nearest descriptions for the same red-center tile before and after the red shape changes. Then ask the same question about blue with red fixed. A description can be relevant somewhere in the image and still provide weak evidence about the local tile.

## Run the checkpoint study

The donor is `Qwen/Qwen2.5-VL-7B-Instruct` at `cc594898137f460bfe9f0759e9844b3ce807cfb5`. The official matching bank is `McGill-NLP/contextual_embeddings-qwen2.5-vl-7b` at `ba93850e63c242015101f59ec9a22ad1029deb00`. Use local snapshots of both. The bank takes 29.6 GB for all eight shards. A two-layer check with layers 4 and 27 takes 7.4 GB. The bank's release identifies the Qwen2.5-VL-7B-Instruct model family. Its metadata lists layers and width and leaves the exact input-checkpoint hash unspecified. [Model revision](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5), [bank revision](https://huggingface.co/McGill-NLP/contextual_embeddings-qwen2.5-vl-7b/tree/ba93850e63c242015101f59ec9a22ad1029deb00).

A local corpus is unnecessary for this study. If the official bank needs staging, use the Hub model snapshot command outside the experiment. Keep the download outside the checkout.

```bash
hf download McGill-NLP/contextual_embeddings-qwen2.5-vl-7b \
  --revision ba93850e63c242015101f59ec9a22ad1029deb00 \
  --include metadata.json 'layer_*/embeddings_cache.pt'
```

Set `BANK` to the snapshot directory printed by the command. From the repository root, verify the expected files and run. The two commands below can be run independently. The second verifies each shard before using it. Only the model run needs CUDA and the local BF16 donor. If only layers 4 and 27 are available, append `--bank-layers 4 27` to either command. The output records the layers searched.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --offline --no-sync python -m research_track.checkpoints.latentlens "$BANK" --check-bank
uv run --offline --no-sync python -m research_track.checkpoints.latentlens "$BANK" \
  --split test --out /tmp/arena-latentlens-test.json
```

The run writes a fresh JSON result. It searches every row in the selected shards with FP32 cosine on normalized vectors, then merges per-shard top-five lists. Exact score ties use the smaller row ID within a shard and the earlier bank layer between shards. Bank tensors are read-only CPU memory maps after their SHA-256 checks and load with `weights_only=True`. The default CUDA candidate tile is at most 56 MiB in FP32 before normalization and temporary scores. `--chunk-rows` can lower that bound. The donor weights dominate VRAM. The output records measured peak allocated and reserved CUDA memory. It also records patches, image positions, decoded terms, prefixes, full descriptions, bank row IDs, bank layers and scores.

## What the comparison measures

The renderer uses seed 29 and fifteen worlds split 9/3/3 into train, validation and test. Each world contributes four images crossing the two red and blue shapes. The default examines all twelve test images, with three visual tokens per image at each query layer. Every image gets the same generic image-first prompt, `Describe this image.` The shape alternatives enter the analysis only after extraction. Layer 0 is the visual representation entering the language model. Query layer `i` for the bank layers is the output after `i` text decoder blocks, without the terminal normalization.

The image-token mask must agree with the post-merge spatial grid and form one contiguous run. The red and blue centers follow renderer coordinates. A seeded displacement chooses a tile that is pure background across all four siblings. This foil uses the same patch area, prompt and image pass. The report retains the geometry so you can examine failures and compare whole worlds. With three test worlds, summarize them as paired cases and keep the per-world scores visible.

| Method | Candidates | Scoring |
| --- | --- | --- |
| LatentLens, cross layer | Every row in the selected official bank layers | Rowwise cosine, merged top five |
| LatentLens, same layer | Rows in the bank layer matching the query, where available | Rowwise cosine, top five |
| Caption-shift control | A seeded bijection of bank descriptions within each text layer | Reuse the cross-layer hits' scores and attach shifted descriptions |
| EmbeddingLens | Input vocabulary embedding rows | Rowwise cosine, top five |
| LogitLens, direct head (`logit`) | Model output vocabulary rows | Direct unembedding inner product, top five |

The `logit` baseline applies the output matrix directly to each visual state, following [§3.1](https://arxiv.org/html/2602.00462v6#S3.SS1). The [authors’ controlled experiment](https://github.com/McGill-NLP/latentlens/blob/fa7ae88/reproduce/scripts/run_logitlens.py#L189-L196) applies a final normalization first.
On this Qwen donor, the final normalization’s learned weights can change which words rank highest.

With all eight layers, cross-layer search gives each query more candidates. The [five winning rows](https://github.com/McGill-NLP/latentlens/blob/fa7ae88/latentlens/index.py#L111-L164) can repeat a word. At query layer 0 there is no corresponding text layer in the bank. The embedding baseline is scored separately.
For each query layer, `cross_top1` counts first-place matches by text layer and shows how often the most frequent row wins. [Figure 4](https://arxiv.org/html/2602.00462v6#S4.SS3) counts all five ranks.
A frequent match can reflect corpus density, shared geometry or a generic image feature. Examine its frequency at target and background patches before interpreting it locally. [LatentLens method and hub analysis](https://arxiv.org/html/2602.00462v6).

**Make a prediction first.** Do the red and blue patches prefer the correct literal shape name to the alternative more often than the background patch does? In how many matched pairs does the target patch switch from the old correct shape name to the new correct shape name, with the other name absent each time?

Score token pieces for every method. For contextual rows also score causal prefixes and full descriptions separately. In each list of five, count `circle`, `square` and `triangle` as whole words, ignoring case. Count each name at most once. The correct name contributes +1 and its alternative contributes −1. Both or neither gives 0.
A local win means the target tile gets a greater contrast than its background foil. A sibling switch requires +1 in both images while the other object's shape is fixed. The output gives all eligible denominators and counts, plus the mean target-minus-background contrast separately for each world.
Causal prefixes require the pinned tokenizer to reproduce the stored token ID at the stored position. Missing prefixes are marked, and the prefix comparison uses rows with all five prefixes verified. A whole description can include a shape after the matched token, especially when its prefix was deduplicated.

Each query layer also reports `prefix_common_support`. Use it to compare cross-layer retrieval, same-layer retrieval where available, and the caption-shift control. A patch row qualifies when all five prefixes verify for every included method. A localization pair needs both the target and its matched background to qualify. A sibling pair needs both edited target rows to qualify. Sibling scoring uses those two target rows even if a background prefix is missing. The report shows eligible counts, total counts and fractions for patches, target rows, both pair types and the worlds contributing localization pairs. The per-method prefix summaries still show what each method retrieves on its own verified rows. Coverage matters because a method can appear stronger by having prefixes available on easier cases. The common-support results describe the shared eligible cases.

**Optional control · 2 minutes.** Replace one comparison with a swap. In `patches`, choose a world, a `query_layer` and an image where `red` and `blue` differ. Exchange the two centers’ lists of five `token` strings from `methods.contextual-cross`. Keep `labels[red]`, `labels[blue]` and the background fixed. Score both assignments.

Try this by hand. Red is a square and blue is a triangle. Neither center names either shape. The background names only triangle. Can red win? What changes after the swap?

<details>
<summary>Worked answer</summary>

Red scores 0 against −1 and wins. Blue scores 0 against +1 and loses. Swapping the lists changes neither result. Red won because the background named its alternative. Even if both centers had said “square”, red would win in either assignment. A win alone cannot tell you which object the reader identified.

</details>

Read the results as literal lexical retrieval. Context can add information from the corpus. A retrieved color or shape word can be generic or describe another object. Test the caption-shift control and the pure-background foil before treating a hit as evidence of spatial grounding.
To test influence on an answer, use the [behavioral comparison](red_worlds.md) and the [patching exercise](../vision/README.md#bonus).

## Provenance and scope

The [pinned LatentLens code and README](https://github.com/McGill-NLP/latentlens/tree/fa7ae88) describe the released library bank as built from a generated concepts corpus with causal prefix deduplication. The paper's original reproduction used a different, Visual Genome bank. That older release is for Qwen2-VL-7B-Instruct. The public Qwen2.5-VL-7B bank repository lacks a separate license declaration in its metadata. The upstream implementation has an MIT license. This checkout keeps source links and hashes, and the run keeps any retrieved captions in the caller's local result. [Upstream bank metadata](https://huggingface.co/McGill-NLP/contextual_embeddings-qwen2.5-vl-7b/blob/ba93850e63c242015101f59ec9a22ad1029deb00/metadata.json), [upstream code license](https://github.com/McGill-NLP/latentlens/blob/fa7ae88/LICENSE).

This study transfers the library’s cosine search to matched scenes. The dashed curves in [Figure 5, November update](https://arxiv.org/html/2602.00462v6#S4.SS4) use three other donors and standardize each coordinate using separate image and text statistics from held-out inputs. Here we normalize each vector to unit length.
The paper’s judge can credit a word that fits something elsewhere in the image. Its percentages use a different patch sample and rubric from the local lexical counts. [LatentLens, Sections 3–4 and Appendix C](https://arxiv.org/html/2602.00462v6).

Run the CPU checks without weights or a bank download. They verify chunked search against dense scores, tie handling, SHA-checked memory mapping, extraction and spatial alignment, and which textual comparisons count as a localization win.

```bash
uv run --offline --no-sync python -m pytest -q research_track/checkpoints/test_latentlens.py
```
