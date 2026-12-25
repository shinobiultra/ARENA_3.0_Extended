# Choose an experiment that could change your mind

A vision model says there is a chair in a photo of a truck. A probe can still recover that the chair is absent. What observation would tell you whether the answer came from the image, the earlier conversation, or a tendency to agree with the question?

Write down two explanations. Construct examples on which they predict different answers before choosing an intervention. Try the same approach on a dataset, a paper, and a training run.

| Start with | What you will test |
|---|---|
| [Eight short experiments](experiments.md) | Compare a metadata-only baseline, an exact belief update, diagnostic pairs, fitted probes, and four other controls. |
| [The DefSim quiz](quiz.md) | Predict what happens when you change one selection rule and remeasure the same sample. |
| [Three paper reviews](reviews.md) | Specify the missing evidence before reading the responses, revisions and decisions. |
| [Twenty project ideas](ideas.md) | Choose a rival explanation and a first comparison you could actually run. |
| [Teaching practices from sixteen courses](courses.md) | Find exercises for planning comparisons, forecasting changes and reading evidence. |
| [A synthetic vision experiment](../vision/README.md) | Vary the pixels, a witness statement and an answer cue separately when the correct answer is known. |

## Run the examples

Use the ARENA environment from the repository root. The first four commands use the standard library. The probe study uses NumPy and fits all eight seeds on CPU.

```bash
uv run --offline --no-sync python -m research_track.experiments.examples.checks --test
uv run --offline --no-sync python -m research_track.experiments.examples.checks
uv run --offline --no-sync python -m research_track.experiments.examples.bottleneck
uv run --offline --no-sync python -m research_track.experiments.examples.quiz_key
uv run --offline --no-sync python -m research_track.experiments.examples.quiet_probe
```

The examples and quiz key reveal their results in the terminal. Try the prediction on the corresponding page first.

## Try a short sequence

1. After [0.6](../../chapter0_fundamentals/instructions/pages/06_%5B0.6%5D_How_to_Know_When_an_Interpretability_Result_Is_Fake.md), predict the conditional DefSim result and name a result that would challenge the sampling explanation.
2. After [11.3](../../chapter11_representation_geometry/instructions/pages/03_%5B11.3%5D_Causal_Abstraction_and_Distributed_Alignment_Search.md), build the symbolic intervention test and three-class update. Identify the cheapest rival that still explains every result.
3. During [10.2](../../chapter10_capstone_research_sprint/instructions/pages/02_%5B10.2%5D_Replicate_and_Critique_a_Fresh_Claim.md), review the BiasFreeBench score decomposition without reading the reveal. Revise the abstract sentence you would allow.
4. Transfer to [12.5](../../chapter12_vlm_interpretability/instructions/pages/05_%5B12.5%5D_Object_Hallucination_and_Modality_Arbitration.md). Test paired histories with shared initial decisions and the same new evidence. Check whether their effect survives controlling for the full initial output distribution and removing access to the first evidence.

The [data attribution and transformations](experiments.md#data-attribution) accompany the DefSim analyses.
