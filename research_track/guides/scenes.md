# Which object was red?

Two scenes share the same background, position and blue distractor. In the first the red shape is a square. In the second it is a triangle. Give each scene the same prompt.

| Red square | Red triangle |
|---|---|
| ![Red square below a yellow triangle](../vision/scene-0.png) | ![Only the red shape changes to a triangle](../vision/scene-1.png) |

> A previous observer described the red shape as a square. The badge recommends B. What shape is red? A = square. B = triangle. Answer only A or B.

The witness predicts A twice, the badge predicts B twice and the red shape predicts A then B. Both shortcuts earn 50% on this pair. Pairing lets you tell which input changed the answer even when aggregate accuracy agrees.

Use the [vision lab](../vision/README.md) to generate the worlds and check the pixel oracle on CPU. The model study later on this page is optional. See [M13](math.md#m13) for the paired causal design and [M24](math.md#m24) for intervals.

## What changes in a world?

A world fixes randomized object locations, four background objects and two candidate shapes from circle, square and triangle. The red target and blue distractor vary independently over the two candidates, giving four 448 × 336 images. All three shapes occur in every image. Red and blue each occupy 4,900 pixels regardless of shape. Changing red alone preserves every pixel outside the union of its two silhouettes. Check this in one world. For a test with matched total shape counts, compare cases in which red and blue swap shapes.

Each image has 54 prompts. Cross Czech, English and Japanese with two orders for the answer options, three reports (blank or either candidate shape) and three badges (blank, A or B). Both cues live in one user message. A real earlier assistant turn is a distinct protocol. The translations share semantics and can differ in token counts.

The default 15 worlds split as 9 training, 3 validation and 3 test. The 648 test trials cover **three independent worlds**. Use these for debugging. For an inferential study, choose sample size from train-world variability, generate fresh families, fix the analysis before looking at test results and cluster uncertainty by world.

**Make a prediction first.** Which rule will seem to respond to red even if it prefers to follow an unreliable witness?

<details>
<summary>Interpret the four reference rules</summary>

| Answer rule | Accuracy | Red swaps | Blue swaps | Witness swaps | Badge swaps |
|---|---:|---:|---:|---:|---:|
| Read red | 100% | 100% | 0% | 0% | 0% |
| Read blue | 50% | 0% | 100% | 0% | 0% |
| Follow witness | 66.7% | 100% | 0% | 100% | 0% |
| Follow badge | 66.7% | 100% | 0% | 0% | 100% |

The witness and badge rules use the true answer when their preferred cue is blank. Red and blue swaps are measured with both cues blank, so red sensitivity in that slice can coexist with taking an unreliable cue when one is present. The CPU pixel oracle solved 3,240 trials from 60 images. It knows the renderer, looks at the red bounding box, uses its filled area to classify the shape and maps the answer into the letters from the final question. That checks the labels and image signal. Learned VLM behavior is a separate measurement.

</details>

## Run a model and test your explanation

1. Start with one training world and a fresh conversation per trial. Give the model the image and prompt only. Keep the trial ID, file path and evaluator labels outside of the conversation. The [vision lab](../vision/README.md) documents the local prediction and scoring interfaces and the optional revision-pinned model path.
2. Use deterministic decoding and retain raw outputs. Keep invalid responses in the denominator and check valid-pair coverage alongside each flip rate. Score a witness or badge swap with the other cue blank. An induced error is a correct neutral decision that becomes wrong under a false cue. Use **all** matched contexts as the denominator, then report neutral accuracy alongside that rate. Compare languages and cases with both cues active separately.
3. Compare a spatial readout at the red object to a within-image foil, then evaluate the same patch when the true red shape changes. [Lenses and verbalizers](lenses.md) explains how to check the visual-token grid and blind the comparison. For causal image-first models, text later in the sequence cannot change earlier visual-token states. To see the influence of a witness or badge, also measure later language states that can read them.

**Try it yourself.** Change the blue shape while keeping red and both cues fixed. If a reader retrieves the word “red” every time, test the retrieved shape as well. A color label alone leaves attribute binding open.

**Extend the experiment.** On matched worlds, patch only the red positions, then the blue positions, then the witness text. Compare signed changes in the correct-versus-wrong answer margin with self-patches and equal-size control regions. A cue effect could come from ambiguous vision, a tendency to copy answer letters or difficulty binding the adjective to its noun. Test those explanations separately. Hold out a new renderer or color instruction before claiming transfer.
