# Mechanistic interpretability research guides

A model compares **9 and 23**. Beside them is a badge marked **A**. It picks A and says it used the numbers. Keep the numbers fixed and switch the badge. Now try to explain what happened with an internal readout, then test your explanation by changing a state inside the model.

The same questions guide the rest of the track. Is the information available to a reader? Does the model report it? Does changing it change the answer? Which training stage made that change possible?

Use [twelve tests of research skills](skills.md) to choose a block. For a paper-specific comparison, try the [Anthropic](anthropic_practicum.md) or [Goodfire](goodfire_practicum.md) practicum. Try one of [six course methods](course_cases.md) in place of a weekly comparison. Can a reader transfer when [every distance matches in W31](course_cases.md#w31)? What do [masked photos in W48](course_cases.md#w48) tell you about individual scenes?

## Start with one paired example

1. **Eight minutes.** Open [LatentLens, Qwen2-VL, image 0000](https://bennokrojer.com/vlm_interp_demo/ablations/Qwen_Qwen2-VL-7B-Instruct/image_0000.html). Leave layer 8 selected. Guess the strongest noun for the clock face, then for the sky six squares to its right. Click row 5, column 4, then row 5, column 10, counting from zero. Compare the three readers, then try layers 0 and 24. Text neighbors can come from a different layer from the query. If the viewer is unavailable, use the [matched visual scenes](scenes.md).
2. **Twelve minutes.** Draw three possible causal graphs. In one the model relies on the image. In another the caption determines the answer. In a third the image matters only when the caption is ambiguous. For each, say what an image swap, history swap and verbalizer swap should change.
3. **Twenty minutes.** Run experiment 03 in the [CPU notebook](../labs/Five-Experiments_exercises.ipynb). Make the answer insensitive to vision while keeping retrieval unchanged. For setup see [the labs](../labs/README.md).
4. **Five minutes.** Write two sentences. State what your control showed and propose the smallest test that could still change your explanation.

<details>
<summary>Compare the clock and sky in the published viewer</summary>

| Visual query | Clock face, index 84 | Blue sky, index 90 |
|---|---|---|
| Layer 0 | A clock and steeple, 0.256, text layer 4 | A labeled brown box, 0.173, text layer 2 |
| Layer 8 | A clock and steeple, 0.368, text layer 8 | A labeled brown box, 0.279, text layer 2 |
| Layer 24 | A white tower with two clocks, 0.249, text layer 24 | A tire description, 0.222, text layer 24 |

The phrases paraphrase the nearest descriptions. The numbers are displayed cosine similarities. At layer 8 the EmbeddingLens and LogitLens returned programming-related tokens for the clock query. LatentLens retrieved a relevant object, then at layer 24 added a count the patch did not warrant. Every query has a nearest item. These two selected patches share one scene. Ask if a blinded reader can identify the right local patch among distractors from the **same image** on new scenes. Then test whether swapping the region changes the model's answer.

</details>

## Choose a control

Which features deserve a fixed budget? Can you choose a probe width without peeking at
the evaluation labels? Try [five short experiments](controls.md) in W18, W19, W22,
W35 and W44. Each replaces one comparison and uses the same weekly write-up.

Every week has a course method or a worked comparison. In [thirty-three new cases](comparisons.md),
use a small change to test whether your answer holds. For example, in [W45](comparisons.md#w45),
count the people an alarm interrupts, then change how you group the tickets.

For a longer problem, [prove or disprove a claim](proofs.md). Use W14 to test a perfect
correlation, W31 to predict the effect of deleting a coordinate or W53 to measure the
uncertainty of a two-model audit.

## Follow the comparison through training

In the [badge transformer](dynamics.md), the same small model learns to complete records, imitate demonstrations and then optimize a feedback signal. Both policies start at the same supervised checkpoint and their graders disagree on about one in ten training questions. Work out how a badge swap could change the chosen side while leaving the reported reason intact. The experiment compares both graders, tests whether the model can name the badge when instructed to copy it and checks what happens when each internal attention-head message is swapped.

## Read and experiment

| If you want to understand | Start here |
|---|---|
| Which result would distinguish the mechanisms? | [Research practice](../experiments/README.md) and [the Anthropic sequence](anthropic.md) |
| What does the architecture make easy to see? | [Goodfire research seminar](goodfire.md) and [eight foundational papers](lineage.md) |
| Why does a readout work, and can it predict an intervention? | [Lenses and verbalizers](lenses.md) and [checkpoint comparisons](frontier.md) |
| What changes if we retrain? | [Training stages](dynamics.md) and [the frozen-verifier experiment](shaping.md) |
| Can a model see one thing and report another? | [Matched visual scenes](scenes.md) and [the monitoring audit](monitoring.md) |
| Can you derive a result and test where it fails? | [Math workshop](math_studio.md), [six NumPy experiments](math_cases.md) and [CPU lab commands](../labs/README.md) |
| How can you check your understanding? | [Mathematics M01–M26](math.md), [six predictions on changed cases](quiz.md) and the [qualifying exam](viva.md) |
| How does a question of your own grow over the year? | [One question from W05 to W60, and three projects](thesis.md) and [a short experiment note](note.md) |

Use the [optional research track](../README.md) for the 60 active weeks, reading links, activities and scheduled returns. You can start the visual and lens investigations immediately, then revisit their comparisons with stricter controls in the later blocks. Fit active weeks around deadlines. Keep a single main replication in progress and let longer experiments span multiple weeks.
