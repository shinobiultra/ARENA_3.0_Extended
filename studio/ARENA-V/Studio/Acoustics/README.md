# One sample of silence

A five-second recording contains a single burst of noise. Why might an audio–language model receive a different number of bursts if a driver appends one silent sample? Follow the discrepancy from a buffer to a caption decision, then perform two different interventions on the frozen model’s last rectifier.

**Week 46 · [Worksheet](01-Silence.ipynb) · [Worked key](01-Silence-solutions.ipynb) · [Measurement plan](Design.md)**

Start with the 20-minute diagnostic in exercises 1–2. The full route takes an estimated 85–110 minutes, including threshold fitting, matched controls, a projection derivative and an optional four-inequality interview question. [Signals](../Signals/README.md) develops the spectral intuition. Here the text and audio encoders have pretrained weights, and you must distinguish file semantics, the processor’s output and the model’s ranking.

The notebooks run offline with the standard [Studio requirements](../requirements.txt). Keep this folder together. Run `python check.py` here for six offline release tests. There are no audio files, model weights, human recordings or playback dependencies.

## Make your prediction first

Before opening the result, decide which of these statements implies either of the others.

1. Adding a second burst moves the score toward “two”.
2. One fixed threshold correctly classifies both recordings.
3. The second recording scores higher against the “two” caption than the first.

<details>
<summary>Measurements and interpretation</summary>

**Processor.** At 48 kHz, appending one silent sample takes about 20.83 microseconds. The default 10 s buffer holds two complete copies of a five-second file, but only one copy of the extended file. Across 48 generated sources we verified all 192 predicted equalities of model inputs. These include the explicit zero-padding and next-sample controls. A system that sees only these tensors cannot distinguish the short singleton from its physical ten-second double.

**Frozen checkpoint.** For duration-matched ten-second inputs, define the score as the mean cosine for “two” minus that for “one” across three fixed wordings. The unit is a newly drawn noise source, including its randomized onset and duration.

| Question | Observed |
|---|---:|
| Does adding the second copy increase the score by more than twice the decision guard? | 6/48, exact central 95% limits 4.7–25.2% |
| How many clips and complete pairs succeed at threshold zero? | 35/96 clips, 1/48 pairs |
| Does the threshold fitted on the first 24 rescue later pairs? | It selects zero. Both rules solve 0/24 evaluation pairs. |
| Mean change when adding the second copy | −.005333 |
| Mean changes for the two equal-energy contrasts | −.006671 and −.004339 |
| How many pairs move sufficiently toward “two” by wording? | Number 37, occurrence 4, label 5 |

The majority forecast failed. The number wording alone moves in the expected direction on most sources but still selects “one” on every primary clip. Movement is necessary for joint threshold success. A single similarity can rise even when relative preference falls. For source 0, the mean similarity to “two” rises by .025, while that to “one” rises by .040.

**Mechanism.** From the pooled single-burst state, the initial directional derivative along the observed two-burst displacement gives the correct sign on all 48 sources despite 12–38 rectifier switches per pair. Its mean absolute error is .000630. The derivative uses the observed displacement and cannot independently predict what the acoustic backbone will do.

**Additional exploratory intervention.** We then reran the two endpoints from every source and changed only the projection's hidden response. Extending the initial affine map preserves every movement sign and changes the double-burst decision on source 17. Keeping newly activated units at zero while allowing old units to close loses source 12, the sole jointly correct pair. Fixed-mask affine continuation permits negative hidden values, so the two interventions answer different questions. Neither establishes a dedicated counting circuit.

The sign result concerns this synthetic generator, fixed prompts, checkpoint and measurement rule. It cannot characterize human event judgements, natural environments or the whole CLAP family. Prompt effects, the controls, the extra row/column diagnostics and the gate interventions are descriptive. No unreported sources were excluded.

</details>

## Inspect the evidence

[Design.md](Design.md) records the analysis choices made before inspecting caption scores. This was an exploratory study without external registration. The second gate replay and the four-inequality adaptation followed the main run. All sources are available to the learner. The split is a demonstration of calibration on separate cases, with no concealed test set.

| File | Meaning |
|---|---|
| [bursts.py](bursts.py) | Fresh noise from a per-source seed, plus the offline reader and integrity checks |
| [Scores.csv](Scores.csv) | One row per source and full-length clip, in A, B, L, E, G, R order. Sum of squared samples and six unscaled cosines in the prompt order in [Run.json](Run.json) |
| [Readout.csv](Readout.csv) | Onset, duration, peak, both raw projection lengths, cosine between audio vectors, vector contractions for the tangent and gate correction, autograd derivative, switch count and six input fingerprints |
| [Gates.csv](Gates.csv) | Separate follow-up. Squared tangent length, two intervened B margins, units opened and closed, maximum absolute deviation of the reproduced unedited cosines |
| [Run.json](Run.json) and [Followup.json](Followup.json) | Recorded revisions, versions and SHA-256 digests. The second receipt names the first. [check.py](check.py) verifies the chain, source synthesis and numerical identities. |

Each processor fingerprint covers contiguous bytes of the FP32 feature tensor of shape [1, 1, 1001, 64], then the Boolean length flag. The extractor explicitly tested tensor equality before reusing scores. The waveform generator never reads an audio dataset. The checkpoint produced the pooled states and projected vectors in FP32. Final normalization of the audio vectors, renormalization of the text features and cosine reductions used FP64. For the first source, unscaled joint-forward logits agreed within 1.34 × 10⁻⁷ on both primary clips. In the follow-up, all 96 unedited six-score vectors matched the main table exactly here.

## Optional checkpoint replay

The [Apache-2.0 model card](https://huggingface.co/laion/clap-htsat-unfused/blob/8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a/README.md) covers the released checkpoint. No weights or upstream media are redistributed. [Assets.csv](Assets.csv) lists every required file, byte count and SHA-256. Append each name to the immutable base URL in [Run.json](Run.json). The weights digest also matches the publisher's [LFS metadata](https://huggingface.co/api/models/laion/clap-htsat-unfused/revision/8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a?blobs=true).

Use a separate Python 3.12 environment. The recorded CPU run used PyTorch 2.16.0+cpu, NumPy 2.3.5, Transformers 4.57.3, tokenizers 0.22.2 and requests 2.34.2. Use a current patched PyTorch build. The extractor checks each asset before parsing, uses the installed CLAP and RoBERTa implementations, and reads only tensor weights with PyTorch's restricted loader. It never imports code from the model repository. The network flag only retrieves missing pinned assets. Omit it for an already populated cache. Keep that dedicated cache separate from the course files.

From this directory, choose fresh output paths. The two scripts run on one CPU thread each, in sequence. Both refuse to reuse an output directory.

```bash
python replay.py --cache /tmp/arena-clap-assets --output /tmp/arena-clap-main --download
python freeze.py --cache /tmp/arena-clap-assets --evidence /tmp/arena-clap-main --output /tmp/arena-clap-followup
```

[Main extraction](replay.py) used about 93 CPU seconds and [follow-up](freeze.py) about 33. Peak process memory was 1,582 MiB. The asset cache is about 590 MiB. Runtime and the last numerical digits can vary. Compare cosines with a tolerance, inspect the decision guards and recheck all exact within-run processor identities. A change in the short-file rule warrants a separate measurement.

## Read the sources with a question in hand

- [Wu et al., Large-scale Contrastive Language-Audio Pretraining, §§2.3 and 3.1–3.4](https://arxiv.org/abs/2211.06687). Trace the 48 kHz setting and the two projections. Stop at the first bullet in §3.4. Predict the result one sample either side of five seconds. The long-clip fusion branch is outside this experiment.
- [Pinned preprocessor](https://huggingface.co/laion/clap-htsat-unfused/blob/8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a/preprocessor_config.json) and [Transformers feature extraction](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/clap/feature_extraction_clap.py#L202-L258). Which code path repeats a complete file? Where does the extractor form the spectrogram?
- [CLAP projection implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/clap/modeling_clap.py#L981-L997) alongside the [joint forward](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/clap/modeling_clap.py#L1750-L1766). Locate the gate, both normalizers and the asymmetric learned scales. Which changes could alter rankings?
- [Thrush et al., Winoground, §3.2](https://arxiv.org/abs/2204.03162). Translate the two selection criteria to an audio–text matrix. Which inequalities remain invariant to a row offset?
