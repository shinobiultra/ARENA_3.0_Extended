# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Change one word halfway", "icon": "1-circle-fill", "subtitle": "(18%)"},
    {"title": "The word, the picture or the clock?", "icon": "2-circle-fill", "subtitle": "(28%)"},
    {"title": "A planted circuit", "icon": "3-circle-fill", "subtitle": "(28%)"},
    {"title": "One block of the UNet", "icon": "4-circle-fill", "subtitle": "(8%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(12%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(6%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [13.2] Denoising-Time Causal Patching
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-2.png" width="350">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# Introduction
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Stable Diffusion draws "a photo of a red car on a beach" in 20 steps, from pure static to a finished picture. Suppose you change your mind on the way. For the first two steps the prompt says *red*. For the other 18 steps it says *blue*. Which car do you get?

- **A blue one.** *Blue* had 18 steps and *red* had two, and after two steps the canvas still looks like static.
- **A red one.** Something was settled in those two steps, and 18 steps can't undo it.
- **Something in between**, such as a purple car, or a red car with blue doors.

Then do the same with the other words. Swap *car* for *bicycle*, *beach* for *snow*, *photo* for *oil painting*. Does each word stop mattering at the same step? If not, which goes first?

You'll find out in half an hour, in a strip of pictures that you made yourself. The rest of the lesson is about the harder question: *why* does a word stop mattering?

In this section you will:

- write Stable Diffusion's denoising loop so that it can stop and go on from any step, and swap one word of the prompt on the way;
- build three starting points for the new word, so that three explanations of the result make three different predictions, and count what happens in 32 swaps;
- test a popular score on pictures that show nothing at all;
- patch single layers at single steps in a tiny model where we planted the answer, then hold single blocks of Stable Diffusion's UNet.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [13.1] Diffusion Models and Cross-Attention Attribution and [1.4.1] Indirect Object Identification.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
If activation patching is new, [1.4.1](../../../chapter1_transformer_interp/exercises/part41_indirect_object_identification/1.4.1_Indirect_Object_Identification_exercises.ipynb) builds it for a transformer: run a clean and a corrupt prompt, copy one activation from the clean run into the corrupt one, and see how much of the clean answer comes back.

**Activation patching in one paragraph.** A patch copies one activation from a *donor* run into a *recipient* run, and we look whether the recipient's output moves towards the donor's. In a diffusion model every patch has a place *and* a time: which activation, at which denoising step.
The trap: a patch that works shows that the donor's information was *there*. It doesn't show that the model decided there, or that nothing else could have had the same effect. That's why the controls take up more room in this lesson than the patches.
Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds the bootstrap intervals drawn around our curves.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Change one word halfway

You'll write the denoising loop, start it in the middle, and make one strip of pictures per word: the new word takes over at step 1, 2, 3 and so on.

> ##### Learning Objectives
>
> - Implement a guided denoising loop that can go on from any saved state
> - Explain why swapping the prompt at step *k* is the same as patching the whole latent at step *k*
> - Compare when four kinds of words stop changing the picture

### 2️⃣ The word, the picture or the clock?

Three explanations fit the strip. You'll write down what each predicts, build the starting points that separate them, and count over eight scenes.

> ##### Learning Objectives
>
> - Turn three explanations into three different predictions before running anything
> - Implement the comparison and its two controls, and a reader that may answer "nothing"
> - Measure how a score with only two choices behaves on a picture of nothing

### 3️⃣ A planted circuit

Now you go inside a step. You'll patch one layer at one call in a tiny model where we chose the place of the answer, then in one where nobody did.

> ##### Learning Objectives
>
> - Implement an activation cache and a patch hook keyed by denoising call and layer
> - Sweep every (layer, call) and compare with controls that should fail
> - Compare when the toys and Stable Diffusion stop listening to their label or prompt

### 4️⃣ One block of the UNet

You'll hold one block of Stable Diffusion at another prompt's values for a whole run and see what comes along.

> ##### Learning Objectives
>
> - Implement a patch between two runs that share a batch
> - Compare what each block carries for a colour word and for a thing word

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict what happens with another word, another number of steps or weaker guidance
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Predict from the data alone when noise hides a class, and look for explanations that our controls can't rule out.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

You need a CUDA GPU with 8 GB for Stable Diffusion 1.5 (the whole notebook uses about 5 GB and took 21 minutes on a laptop GPU that had other work too). The toys of Part 3 and all tests run on a CPU.
The first run downloads Stable Diffusion 1.5 (about 2.2 GB in fp16) and CLIP ViT-B/32 (about 0.6 GB). Treat the difficulty ratings and time estimates as relative.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import itertools
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from IPython.display import display
from torch import Tensor, nn
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter13_image_generation_interpretability").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter13_image_generation_interpretability.exercises.part2_denoising_time_causal_patching import tests, utils
from chapter13_image_generation_interpretability.exercises.part2_denoising_time_causal_patching.utils import (
    N_STEPS, IMAGE_SIZE, ActivationCache, ActivationPatch, PlantedDenoiser, UnplantedDenoiser, make_prompt,
    make_schedule, render_object_world, all_labels, toy_pairs,
)

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Change one word halfway
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The loop, again, but with a door in it

Stable Diffusion doesn't work on pixels. It denoises a small **latent**, 4 channels of 64 x 64 numbers, and a decoder turns the finished latent into a picture of 512 x 512 pixels.
Each of the 20 steps does three things.

1. The UNet looks at the latent twice, once with the prompt and once with an empty prompt, and predicts the noise in it.
2. **Guidance** moves from the empty-prompt answer towards the prompt's answer, and past it: `empty + 7.5 * (prompted - empty)`. That's what makes the picture follow the words.
3. The scheduler (DDIM, from 13.1) uses this prediction to take one step to a slightly less noisy latent. No new noise is added, so the same start and the same prompts always give the same picture.

We want to stop the loop at any step, look at the latent, and go on with another prompt. So the loop gets a `first_step`, and it hands back every latent on the way.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pipe = utils.load_sd15(device)
clip_model, clip_processor = utils.load_clip(device)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a denoising loop that can start in the middle

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `denoise_sd(unet, scheduler, prompt_embeds, latents, *, first_step=0, n_steps=20, guidance=7.5)` for a batch of `n` pictures.

- `latents` has shape `[n, 4, h, w]`: the latents just before step `first_step`.
- `prompt_embeds` has shape `[2n, tokens, width]`: first the `n` empty prompts, then the `n` real ones. So give the UNet the latents twice, in one batch of `2n`.
- Call `scheduler.set_timesteps(n_steps, device=...)` first. `scheduler.timesteps` then holds the noise levels in the order in which you visit them. Skip the first `first_step` of them.
- The UNet call is `unet(x, timestep, encoder_hidden_states=prompt_embeds, return_dict=False)[0]`, and the update is `scheduler.step(noise, timestep, latents, eta=0.0, return_dict=False)[0]`.

Return a list: the latents you were given, then the latents after every step you took. With `first_step=0` entry `k` is therefore the latent just before step `k`, and the last entry is the finished one.
Keep `@t.inference_mode()` above the function, or the stored gradients will fill your GPU.

<details><summary>Hint</summary>

`.chunk(2)` splits the UNet's answer back into two halves. Which half belongs to the empty prompts?

</details>

<details><summary>Expected output</summary>

`All tests in `test_denoise_sd` passed!` The test uses a stand-in UNet and scheduler that you can follow by hand.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.inference_mode()
# def denoise_sd(unet, scheduler, prompt_embeds: Tensor, latents: Tensor, *, first_step: int = 0, n_steps: int = 20, guidance: float = 7.5) -> list[Tensor]:
#     """Guided DDIM from step `first_step` on. Returns the given latents and the latents after every step taken."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def denoise_sd(unet, scheduler, prompt_embeds: Tensor, latents: Tensor, *, first_step: int = 0, n_steps: int = 20, guidance: float = 7.5) -> list[Tensor]:
    """Guided DDIM from step `first_step` on. Returns the given latents and the latents after every step taken."""
    scheduler.set_timesteps(n_steps, device=latents.device)
    states = [latents]
    for timestep in scheduler.timesteps[first_step:]:
        noise = unet(t.cat([latents, latents]), timestep, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
        empty, prompted = noise.chunk(2)
        guided = empty + guidance * (prompted - empty)
        latents = scheduler.step(guided, timestep, latents, eta=0.0, return_dict=False)[0]
        states.append(latents)
    return states
# END SOLUTION
# HIDE
if MAIN:
    tests.test_denoise_sd(denoise_sd)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`utils.Runner` wraps your loop: `runner.run(prompts, latents, first_step=0)` embeds the prompts, calls `denoise_sd` in batches that fit on a small card, and returns all states as one tensor `[states, n, 4, 64, 64]`. `runner.pictures(latents)` decodes latents to pictures.

Here are the two cars from the introduction, each with its own word for all 20 steps and both from the same static. Below them is the red car's latent on the way, decoded as if it were finished.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

runner = utils.Runner(pipe, denoise_sd)
red_car, blue_car = make_prompt("red", "car", "on a beach"), make_prompt("blue", "car", "on a beach")
start = runner.noise([0])  # the static of seed 0, [1, 4, 64, 64]
red_states, blue_states = runner.run([red_car], start), runner.run([blue_car], start)
utils.show_grid([runner.pictures(t.cat([red_states[-1], blue_states[-1]]))], column_titles=[red_car, blue_car], size=2.6)
LOOK = [0, 2, 4, 8, 12, 16, 20]
utils.show_grid([runner.pictures(red_states[LOOK, 0])], column_titles=[f"after {k} steps" for k in LOOK], title="The red car's latent on its way", size=1.6)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/two_cars.png" width="520">
<img src="media/latent_on_its_way.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One word changed, and yet the two cars don't stand in quite the same way. Even a colour word reaches the whole picture a little.

Look at the second row. After two steps of *red* the latent is static to your eye, and after four it's hardly better.

**Make a prediction first:** we take the latent of the red run after two steps and go on with "a photo of a **blue** car on a beach" for the other 18. Which colour is the car: blue, red, or something in between?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

after_two = runner.run([blue_car], red_states[2], first_step=2)[-1]
utils.show_grid([runner.pictures(t.cat([red_states[-1], after_two, blue_states[-1]]))], column_titles=["red for all 20 steps", "red for 2 steps, then blue for 18", "blue for all 20 steps"], size=2.6)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/two_steps_of_red.png" width="760">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Answer</summary>

It's red. Two steps out of 20 were enough. Eighteen steps in which the prompt said *blue*, with guidance pushing towards it, didn't bring back the blue car.
And it isn't only the colour: the car stands where the red car stands.

One picture is an anecdote, so don't trust it yet. You'll count over other scenes and other static in Part 2.

</details>

##### Question - is this activation patching? What are the donor, the recipient and the activation?

<details><summary>Answer</summary>

Yes. The donor is the run with *red*, the recipient is the run with *blue*, and the activation is the whole latent just before step 2.

Nothing in the loop is random after the start, so the rest of a run depends on only two things: the latent now and the prompts still to come. Copy the donor's whole latent into the recipient at step *k*, and the recipient becomes a run that heard *red* for *k* steps and *blue* afterwards.
So "patch the whole latent at step *k*" and "swap the prompt at step *k*" are the same experiment. This holds only because both runs start from the same static, the sampler adds no new noise, and we copy *all* of the latent.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - one strip per word

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `switch_strip(run, old_prompt, new_prompt, start, steps)`. For every `k` in `steps`, draw a picture that hears `old_prompt` for the first `k` steps and `new_prompt` from step `k` on. Return the finished latents, stacked in the order of `steps`: `[len(steps), 4, 64, 64]`.

- `run(prompts, latents, first_step)` is `runner.run`. It returns `[states, n, 4, 64, 64]`.
- `start` is the static, `[1, 4, 64, 64]`.
- `k = 0` is a picture that never heard the old prompt, and `k = 20` is one that never hears the new one.

Denoising steps are what costs time here. The old prompt's run is the same for every `k`, so compute it once.

<details><summary>Hint</summary>

What does `run` give back if you ask it to start at step 20? Do you need a special case?

</details>

<details><summary>Expected output</summary>

`All tests in `test_switch_strip` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def switch_strip(run, old_prompt: str, new_prompt: str, start: Tensor, steps: list[int]) -> Tensor:
#     """Finished latents [len(steps), 4, 64, 64] of runs that hear the old prompt for k steps and the new one after that."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def switch_strip(run, old_prompt: str, new_prompt: str, start: Tensor, steps: list[int]) -> Tensor:
    """Finished latents [len(steps), 4, 64, 64] of runs that hear the old prompt for k steps and the new one after that."""
    old_states = run([old_prompt], start, first_step=0)
    return t.cat([run([new_prompt], old_states[k], first_step=k)[-1] for k in steps])
# END SOLUTION
# HIDE
if MAIN:
    tests.test_switch_strip(switch_strip)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now four words. Every row below starts from the same static with the same old prompt, "a photo of a red car on a beach", and swaps one word at step *k*:

- **colour:** *red* becomes *blue*
- **thing:** *car* becomes *bicycle*
- **place:** *on a beach* becomes *in the snow*
- **style:** *a photo of* becomes *an oil painting of*

So all four rows end in the same picture on the right, where the new word never comes. Each starts from its own picture on the left, where the old word was never there.

**Make a prediction first:** in which order do the four words stop getting their way? Write the four down, from the one that is settled first to the one you can still change last.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

STEPS = [0, 1, 2, 3, 4, 5, 6, 8, 11, 20]
new_prompts = {
    "colour: red to blue": make_prompt("blue", "car", "on a beach"),
    "thing: car to bicycle": make_prompt("red", "bicycle", "on a beach"),
    "place: beach to snow": make_prompt("red", "car", "in the snow"),
    "style: photo to oil painting": make_prompt("red", "car", "on a beach", style="an oil painting of"),
}
strips = {name: runner.pictures(switch_strip(runner.run, red_car, new, start, STEPS)) for name, new in new_prompts.items()}
canvas = runner.pictures(red_states[STEPS, 0])
utils.show_grid(
    [canvas, *strips.values()], row_titles=["the latent when\nthe word changes", *[name.replace(": ", ":\n") for name in strips]],
    column_titles=[f"new word at step {k}" for k in STEPS[:-1]] + ["never"], title="One word changes at step k. Everything else stays the same.",
)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/switch_strip.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - look at the column for step 4. What is already settled at that moment, and what isn't?

<details><summary>Answer</summary>

The colour is settled: *blue* comes too late and the car stays red. So is the style: the picture is a photo, although the prompt asks for an oil painting from step 4 on.
The thing isn't. *Bicycle* still wins at step 4, and look at what it does: the bicycle stands on the car's spot, on the car's beach. The place isn't settled either. The snow falls around the very car from the last column.

In this scene the words go in the order colour, style, thing, place. That may be surprising. You might expect a picture to be built from large to small: first the place, then the thing, and its paint at the end.
But this is one scene with one static. In Part 2 you'll check colour and thing in eight others.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A denoising loop that adds no noise can be stopped, saved and continued. Swapping the prompt at step *k* is the same as patching the whole latent at step *k*.
- In our first scene two steps of *red* beat 18 steps of *blue*, although the latent still looked like static.
- The words didn't all stop mattering at the same step. Is that so in other scenes? And why does a word stop mattering at all?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ The word, the picture or the clock?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three explanations, one strip

The new word comes at step *k*, and the picture ignores it. Why? Here are three explanations. All of them fit the strip you just made.

- **The old word.** *Red* is in the latent by now, and *red* holds its place against *blue*. A latent that never heard a colour word would still take the new one.
- **The picture.** By step *k* any picture has begun, whatever its words were. There are tones and edges in the latent that the rest of the run builds on, and a new word can't get past them.
- **The clock.** The prompt pulls strongly in the first steps and weakly later. At step *k* it couldn't bring in a new word any more, whatever is in the latent.

To tell them apart we keep the new word and the step, and change only what the new word finds when it arrives:

- **old:** the latent after *k* steps of the old word. That's your strip.
- **filler:** the latent after *k* steps of a prompt with a word in the same slot that says nothing about the question: "a photo of a *nice* car on a beach", or "a photo of a red *object* on a beach".
- **static:** no picture at all. We wipe the latent and put fresh static in its place, with the same mean and the same spread as the latent that was there.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what does each explanation predict?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

No code. Take a step *k* at which the new word fails from the **old** start. For each of the three explanations, write down whether the new word should work from the **filler** start and from the **static** start. Which pair of outcomes would none of the three explain?

<details><summary>Hint</summary>

Take one explanation at a time and ask what it says is missing or in the way. Is that thing still there after the change?

</details>

<details><summary>Solution</summary>

| | filler start | static start |
|---|---|---|
| the old word is in the way | works | works |
| any picture is in the way | fails | works |
| the clock has run out | fails | fails |

The filler start alone can't tell "picture" from "clock", and the static start alone can't tell "old word" from "picture". You need both.

The pair "filler works, static fails" fits none of them. It would mean that the new word needs a picture to work on. That isn't silly: at a late step the model expects a nearly finished picture, and static at that point is something it never met in training. Keep it in mind when you see the results for late steps.

The three can also mix. A share between the extremes, over many scenes, tells you how much each of them matters.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - wipe a latent

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `wipe(latents, seed)` for latents `[n, 4, h, w]`: Gaussian static with the mean and the standard deviation of the latent it replaces, computed separately for every picture and every channel. The result has the same shape, dtype and device, and the input stays as it was.

Why so careful about the mean and the spread? The UNet expects a certain total size of its input at each step. If we got that wrong, the static start could fail for a boring reason.

Draw the static with `t.randn(shape, generator=...)`, where the generator lives on the latents' device and has seed `seed`. Compute in float32, because fp16 is coarse for a standard deviation over 4096 numbers.

<details><summary>Hint</summary>

`keepdim=True` in `.mean((2, 3), ...)` and `.std((2, 3), ...)` gives you shapes that broadcast.

</details>

<details><summary>Expected output</summary>

`All tests in `test_wipe` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def wipe(latents: Tensor, seed: int) -> Tensor:
#     """Fresh Gaussian static with each picture's and channel's own mean and standard deviation."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def wipe(latents: Tensor, seed: int) -> Tensor:
    """Fresh Gaussian static with each picture's and channel's own mean and standard deviation."""
    values = latents.float()
    generator = t.Generator(device=latents.device).manual_seed(seed)
    static = t.randn(latents.shape, generator=generator, device=latents.device)
    return (static * values.std((2, 3), keepdim=True) + values.mean((2, 3), keepdim=True)).to(latents.dtype)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_wipe(wipe)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - one new word, three starting points

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

This is the experiment of the lesson, with its two controls. Implement `three_starts(run, swaps, old_states, filler_states, k, seed)`.

- `swaps` is a list of `n` `utils.Swap` objects. You need `swap.new_prompt`.
- `old_states` and `filler_states` have shape `[21, n, 4, 64, 64]`: every state of the runs with the old prompt and with the filler prompt, for the same `n` swaps.
- From step `k` on, every run hears the new prompt.

Return a dict with the keys `"old"`, `"filler"` and `"static"`, each with the finished latents `[n, 4, 64, 64]`. Make the static start by wiping the *old* run's latent at step `k` with your `wipe` and the given seed.

<details><summary>Hint</summary>

What differs between the three? Only one argument of `run`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_three_starts` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def three_starts(run, swaps: list, old_states: Tensor, filler_states: Tensor, k: int, seed: int) -> dict[str, Tensor]:
#     """Finished latents when the new prompt takes over at step k from the old word's latent, a filler word's latent, or static."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def three_starts(run, swaps: list, old_states: Tensor, filler_states: Tensor, k: int, seed: int) -> dict[str, Tensor]:
    """Finished latents when the new prompt takes over at step k from the old word's latent, a filler word's latent, or static."""
    new_prompts = [swap.new_prompt for swap in swaps]
    starts = {"old": old_states[k], "filler": filler_states[k], "static": wipe(old_states[k], seed)}
    return {name: run(new_prompts, latents, first_step=k)[-1] for name, latents in starts.items()}
# END SOLUTION
# HIDE
if MAIN:
    tests.test_three_starts(three_starts)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Eight new scenes

One beach isn't enough. `utils.make_swaps()` gives you 32 swaps in eight scenes that you haven't seen: a yellow bird in a garden, a red teapot on a table, a green car by a river. Each scene has its own static.
In each scene we swap the colour and we swap the thing, both ways round (*red* to *yellow* and *yellow* to *red*), so a word that is simply stronger than the other can't tilt the result.

Start the cell, which takes about 8 minutes, and go on with the next exercise while it runs.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

swaps = utils.make_swaps()
runs = utils.run_each_once(runner, swaps)  # every prompt of every swap once, for all 20 steps: {(prompt, seed): [21, 4, 64, 64]}
old_states, new_states, filler_states = (t.stack([runs[getattr(s, which), s.seed] for s in swaps], dim=1) for which in ("old_prompt", "new_prompt", "filler_prompt"))

SWITCH_STEPS = (1, 2, 3, 4, 6, 8, 11)
began = time.perf_counter()
finished = {k: three_starts(runner.run, swaps, old_states, filler_states, k, seed=1000 + k) for k in tqdm(SWITCH_STEPS, desc="switch steps")}
print(f"{len(swaps)} swaps x 3 starts x {len(SWITCH_STEPS)} switch steps: {runner.steps_run:,} denoising steps so far, {time.perf_counter() - began:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** below are the eight colour swaps at step 4. The first row is the old colour for all 20 steps, and the last row is the new one. Between them the new colour takes over at step 4 from each of the three starts. In which of the three rows will you see the new colour?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

AT = 4
shown = [i for i, s in enumerate(swaps) if s.kind == "colour"][::2]  # one direction per scene
rows = [old_states[-1, shown], *[finished[AT][start][shown] for start in ("old", "filler", "static")], new_states[-1, shown]]
utils.show_grid(
    [runner.pictures(row) for row in rows], column_titles=[swaps[i].name for i in shown],
    row_titles=["old colour\nall the way", "new from step 4\nstart: old", "new from step 4\nstart: filler", "new from step 4\nstart: static", "new colour\nall the way"], title="The new colour takes over at step 4 of 20",
)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/three_starts.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Answer</summary>

In the static row most pictures have the new colour, each in a scene of its own: the wipe took the old scene away. In the filler row most have it too.
In the old row most don't. The place and mostly the pose are those of the first row, and the colour is the old one or a mixture: a teapot between red and yellow is orange, and a backpack between green and blue is teal.

</details>

Eight columns are still few, and it's tempting to see what you hope for. So let a machine read the pictures, and count.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - read a word off a picture

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

CLIP (12.1) scores how well a sentence fits a picture. Implement `read_words(clip_model, clip_processor, pictures, sentences)`, which returns one word per picture: the word whose sentence CLIP likes best.

`sentences` is a dict from words to sentences, such as `{"red": "a picture of a red car", "blue": "a picture of a blue car", ..., "nothing": "meaningless random noise"}`.
The reader chooses from ten colours, or from 16 things, and it can say "nothing". You'll soon see why that matters.

- `clip_processor(text=[...], images=pictures, return_tensors="pt", padding=True)` prepares the inputs. Move them with `.to(clip_model.device)`.
- `clip_model(**inputs).logits_per_image` has shape `[pictures, sentences]`.

<details><summary>Hint</summary>

A dict keeps its order. So the sentence with index `j` belongs to which word?

</details>

<details><summary>Expected output</summary>

`All tests in `test_read_words` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.inference_mode()
# def read_words(clip_model, clip_processor, pictures: list, sentences: dict[str, str]) -> list[str]:
#     """For each picture, the word whose sentence CLIP finds most fitting."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def read_words(clip_model, clip_processor, pictures: list, sentences: dict[str, str]) -> list[str]:
    """For each picture, the word whose sentence CLIP finds most fitting."""
    inputs = clip_processor(text=list(sentences.values()), images=pictures, return_tensors="pt", padding=True).to(clip_model.device)
    best = clip_model(**inputs).logits_per_image.argmax(dim=-1)
    words = list(sentences)
    return [words[i] for i in best.tolist()]
# END SOLUTION
# HIDE
if MAIN:
    tests.test_read_words(read_words)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A reader has to earn our trust on pictures where we know the answer. We use a swap only if the reader finds the old word in the picture that heard the old word all the way, and the new word in the one that heard the new word all the way. This rule looks only at runs without any switch, so it can't favour one of the three starts.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def read_all(latents: Tensor) -> list[str]:
    """The reader's word for the finished latent of every swap, each with its own list of choices."""
    return [read_words(clip_model, clip_processor, [picture], swap.sentences)[0] for swap, picture in zip(swaps, runner.pictures(latents))]

old_read, new_read = read_all(old_states[-1]), read_all(new_states[-1])
trusted = [i for i, s in enumerate(swaps) if old_read[i] == s.old and new_read[i] == s.new]
for kind in ("colour", "thing"):
    print(f"{kind} swaps: the reader gets both pictures right in {sum(swaps[i].kind == kind for i in trusted)} of {sum(s.kind == kind for s in swaps)}")
print("not used:", [f"{swaps[i].name} (read as {old_read[i]} and {new_read[i]})" for i in range(len(swaps)) if i not in trusted])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">colour swaps: the reader gets both pictures right in 16 of 16
thing swaps: the reader gets both pictures right in 16 of 16
not used: []</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the plot below has one panel for the colour swaps and one for the thing swaps. It shows the share of pictures in which the *new* word wins, by the step at which it takes over, for the three starts. Sketch six lines. Where do the two red lines (old start) fall below one half? Where does the blue line (static) go?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

reads = {k: {start: read_all(latents) for start, latents in finished[k].items()} for k in tqdm(SWITCH_STEPS, desc="reading")}
STARTS = ("old", "filler", "static")
used = {kind: [i for i in trusted if swaps[i].kind == kind] for kind in ("colour", "thing")}
scenes = {kind: np.array([swaps[i].scene for i in used[kind]]) for kind in used}
shows_new = {kind: {start: np.array([[reads[k][start][i] == swaps[i].new for k in SWITCH_STEPS] for i in used[kind]], dtype=float) for start in STARTS} for kind in used}
utils.plot_starts(shows_new, scenes, SWITCH_STEPS)
table = pd.DataFrame({f"{kind}, {start}": shows_new[kind][start].mean(0) for kind in used for start in STARTS}, index=pd.Index(SWITCH_STEPS, name="switch at step")).T
print("share of pictures that show the new word\n" + table.round(2).to_string())
for kind in used:
    words = [(reads[AT]["old"][i], swaps[i]) for i in used[kind]]
    is_new, is_old = np.mean([w == s.new for w, s in words]), np.mean([w == s.old for w, s in words])
    print(f"{kind} swaps, old start, step {AT}: {is_new:.2f} show the new word, {is_old:.2f} the old word, {1 - is_new - is_old:.2f} another one")

gaps = {}  # paired: the same swap from two starts, mean and 95% interval over scenes
for kind, (better, worse) in itertools.product(used, (("filler", "old"), ("static", "filler"))):
    bands = zip(*utils.scene_band(shows_new[kind][better] - shows_new[kind][worse], scenes[kind]))
    gaps[f"{kind}, {better} - {worse}"] = [f"{m:+.2f} [{low:+.2f}, {high:+.2f}]" for m, low, high in bands]
print("\nhow much more often the new word wins from one start than from another\n" + pd.DataFrame(gaps, index=pd.Index(SWITCH_STEPS, name="step")).to_string())


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/three_starts_counted.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">share of pictures that show the new word
switch at step    1     2     3     4     6     8     11
colour, old     0.94  0.56  0.31  0.19  0.00  0.00  0.00
colour, filler  1.00  0.94  0.88  0.81  0.44  0.38  0.25
colour, static  0.94  1.00  0.75  0.88  0.94  0.69  0.31
thing, old      1.00  1.00  0.94  0.88  0.56  0.12  0.00
thing, filler   1.00  0.94  0.88  0.81  0.75  0.62  0.12
thing, static   1.00  1.00  1.00  1.00  0.81  0.62  0.19
colour swaps, old start, step 4: 0.19 show the new word, 0.62 the old word, 0.19 another one
thing swaps, old start, step 4: 0.88 show the new word, 0.12 the old word, 0.00 another one

how much more often the new word wins from one start than from another
      colour, filler - old colour, static - filler   thing, filler - old thing, static - filler
step                                                                                           
1     +0.06 [+0.00, +0.19]    -0.06 [-0.19, +0.00]  +0.00 [+0.00, +0.00]   +0.00 [+0.00, +0.00]
2     +0.38 [+0.19, +0.62]    +0.06 [+0.00, +0.19]  -0.06 [-0.19, +0.00]   +0.06 [+0.00, +0.19]
3     +0.56 [+0.38, +0.75]    -0.12 [-0.50, +0.25]  -0.06 [-0.38, +0.19]   +0.12 [+0.00, +0.38]
4     +0.62 [+0.38, +0.88]    +0.06 [-0.13, +0.25]  -0.06 [-0.38, +0.19]   +0.19 [+0.00, +0.44]
6     +0.44 [+0.25, +0.62]    +0.50 [+0.25, +0.75]  +0.19 [-0.06, +0.44]   +0.06 [-0.12, +0.25]
8     +0.38 [+0.19, +0.50]    +0.31 [+0.12, +0.44]  +0.50 [+0.25, +0.75]   +0.00 [-0.31, +0.25]
11    +0.25 [+0.06, +0.44]    +0.06 [-0.12, +0.25]  +0.12 [+0.00, +0.31]   +0.06 [-0.25, +0.31]</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - which of the three explanations do the counts support, for colours and for things? Does the ordering from your strip hold in the new scenes?

<details><summary>Answer</summary>

**Colours.** All three explanations are right, one after the other.

- At steps 3 and 4 *the old word* is in the way. From its latent the new colour wins in 0.31 and 0.19 of the pictures, and from the filler's latent in 0.88 and 0.81. Wiping the latent brings nothing on top of that which we could tell from zero.
- From step 6 on, *any picture* is in the way too. The filler start falls to 0.44, while static still takes the new colour in 0.94.
- At step 11 even static isn't enough (0.31). *The clock* has nearly run out.

**Things.** A new thing gets its way for longer: 0.88 at step 4 and 0.56 at step 6. At step 8 the old word is in the way (0.12 against 0.62 from the filler).

So the order from your strip holds in the new scenes: the colour first, then the thing. The share of blends doesn't change that. Even if you counted every "other colour" at step 4 as a success, colours would reach 0.38 and things 0.88.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How far apart are colour and thing?

Both swaps happen in the same scene with the same static, so we can compare them pair by pair. For every swap we note the first switch step at which the new word fails from the old start. Then we take the difference between the thing swaps and the colour swaps of the same scene.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def first_failure(values: np.ndarray) -> np.ndarray:
    """For each swap [swaps, steps], the first switch step at which the new word doesn't show (20 if it always does)."""
    return np.array([next((k for k, v in zip(SWITCH_STEPS, row) if v == 0), 20) for row in values])

fails_at = {kind: first_failure(shows_new[kind]["old"]) for kind in used}
common = np.intersect1d(scenes["colour"], scenes["thing"])
difference = np.array([fails_at["thing"][scenes["thing"] == s].mean() - fails_at["colour"][scenes["colour"] == s].mean() for s in common])
mean, low, high = utils.bootstrap_band(difference[:, None])
print(f"a new colour first fails at step {fails_at['colour'].mean():.1f}, a new thing at step {fails_at['thing'].mean():.1f} (means over swaps)")
print(f"thing minus colour, same scene: {mean[0]:.1f} steps, 95% interval {low[0]:.1f} to {high[0]:.1f} over {len(common)} scenes")
print("scene by scene:", {utils.SCENES[s][2] + " " + utils.SCENES[s][4]: float(d) for s, d in zip(common, difference)})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">a new colour first fails at step 3.2, a new thing at step 7.2 (means over swaps)
thing minus colour, same scene: 4.0 steps, 95% interval 3.2 to 4.9 over 8 scenes
scene by scene: {'umbrella on a beach': 2.5, 'car by a river': 4.0, 'bird in a garden': 3.5, 'teapot on a table': 3.0, 'chair in a park': 4.5, 'flower in a forest': 6.5, 'backpack on a bench': 3.0, 'bus in the snow': 5.0}</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

In each of the eight scenes the thing stays open for longer than the colour, by 4.0 steps on average (95% interval 3.2 to 4.9).

The order is solid, but the size is rough. We only tried steps 1, 2, 3, 4, 6, 8 and 11, so a word that fails at "8" may have failed at 7 already.

</details>

## A score for pictures of nothing

Look again at the static start. From a late switch step there isn't enough time left to draw anything.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LATE = 14
colour_swaps = [i for i, s in enumerate(swaps) if s.kind == "colour"]
late_static = runner.run([swaps[i].new_prompt for i in colour_swaps], wipe(old_states[LATE, colour_swaps], seed=1000 + LATE), first_step=LATE)[-1]
late_pictures = runner.pictures(late_static)
late_read = [read_words(clip_model, clip_processor, [p], swaps[i].sentences)[0] for i, p in zip(colour_swaps, late_pictures)]
utils.show_grid([late_pictures[:8]], column_titles=[f"{swaps[i].name}\nreader: {word}" for i, word in zip(colour_swaps[:8], late_read)], title=f"Wiped at step {LATE}, then the new colour", size=1.6)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/wiped_late.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Our reader can say "nothing". Many papers use a simpler score with only two sentences, one for the old word and one for the new. Take CLIP's margin, "how much better does the old sentence fit than the new one", and stretch it so that the new word's own picture gets 0 and the old word's own picture gets 1. This is the recovery score of 1.4.1:

$$\text{recovery of the old word} = \frac{\text{margin(picture)} - \text{margin(new picture)}}{\text{margin(old picture)} - \text{margin(new picture)}}$$

**Make a prediction first:** what recovery will the pictures above get? Near 0, because the old colour isn't there? Near 1? Or something else?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the two-sentence score

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `two_sentence_recovery(clip_model, clip_processor, picture, old_picture, new_picture, old_sentence, new_sentence)`. Give CLIP all three pictures and the two sentences in one call, compute each picture's margin (its logit for the old sentence minus its logit for the new one), and return the recovery of `picture` as a float.

<details><summary>Hint</summary>

Which of the three margins should end up at 0, and which at 1? Check your formula on those two before you run the test.

</details>

<details><summary>Expected output</summary>

`All tests in `test_two_sentence_recovery` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.inference_mode()
# def two_sentence_recovery(clip_model, clip_processor, picture, old_picture, new_picture, old_sentence: str, new_sentence: str) -> float:
#     """CLIP's margin for the old sentence over the new one, scaled so that the new picture scores 0 and the old picture 1."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def two_sentence_recovery(clip_model, clip_processor, picture, old_picture, new_picture, old_sentence: str, new_sentence: str) -> float:
    """CLIP's margin for the old sentence over the new one, scaled so that the new picture scores 0 and the old picture 1."""
    inputs = clip_processor(text=[old_sentence, new_sentence], images=[picture, old_picture, new_picture], return_tensors="pt", padding=True).to(clip_model.device)
    logits = clip_model(**inputs).logits_per_image.float()
    margin, margin_old, margin_new = (logits[:, 0] - logits[:, 1]).tolist()
    return (margin - margin_new) / (margin_old - margin_new)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_two_sentence_recovery(two_sentence_recovery)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

recovery = {}
for i, picture in zip(colour_swaps, late_pictures):
    if i in trusted:
        old_picture, new_picture = runner.pictures(t.stack([old_states[-1, i], new_states[-1, i]]))
        recovery[i] = two_sentence_recovery(clip_model, clip_processor, picture, old_picture, new_picture, swaps[i].sentences[swaps[i].old], swaps[i].sentences[swaps[i].new])
print("recovery of the old colour in a picture of nothing:")
for i, value in recovery.items():
    print(f"  {swaps[i].name:>16}: {value:5.2f}   (the reader says {late_read[colour_swaps.index(i)]!r})")
print(f"mean {np.mean(list(recovery.values())):.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">recovery of the old colour in a picture of nothing:
       red -&gt; blue:  0.15   (the reader says 'nothing')
       blue -&gt; red:  0.76   (the reader says 'nothing')
      green -&gt; red:  0.79   (the reader says 'nothing')
      red -&gt; green:  0.52   (the reader says 'nothing')
    yellow -&gt; blue:  0.66   (the reader says 'green')
    blue -&gt; yellow:  0.31   (the reader says 'nothing')
     red -&gt; yellow:  0.66   (the reader says 'nothing')
     yellow -&gt; red:  0.57   (the reader says 'nothing')
     blue -&gt; green:  0.06   (the reader says 'nothing')
     green -&gt; blue:  0.97   (the reader says 'green')
     yellow -&gt; red:  0.52   (the reader says 'green')
     red -&gt; yellow:  0.36   (the reader says 'green')
     green -&gt; blue:  0.78   (the reader says 'green')
     blue -&gt; green:  0.53   (the reader says 'nothing')
      red -&gt; green:  0.70   (the reader says 'nothing')
      green -&gt; red:  0.65   (the reader says 'nothing')
mean 0.56</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what does a recovery of 0.5 mean, then?

<details><summary>Answer</summary>

On its own, very little. A picture halfway between red and blue gets about 0.5, and so does a picture of gravel.

It's no accident. Take *any* picture and score it twice, once for *red -> blue* and once for *blue -> red*. The margin changes its sign, 0 and 1 change places, and the two recoveries add up to exactly 1. So if you average over both directions, as careful people do, every meaningless picture scores 0.5.
A curve that falls from 1 to 0.5 may look as if "half of the colour" was still there, when nothing is.

What helps: give the reader a way to say "nothing", look at the pictures, and report how good the picture is next to how well it fits the word.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Change the prompts, the seed and the switch step. With `PLAY_BOX` you can also patch only a part of the latent: the box is `(top, left, height, width)` in latent cells, 64 to a side, and only there does the new run get the old run's latent at that step.

Start with the setting below, a yellow bus that is told to be red after three steps. Look closely at its colour. What does it tell you about "the new word has no pull any more"? Then try a box around the bus, or another step.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_OLD, PLAY_NEW, PLAY_SEED = "a photo of a yellow bus in the snow", "a photo of a red bus in the snow", 0  # change these
PLAY_STEP, PLAY_BOX = 3, None  # and these, for example (20, 10, 36, 44)
play_start = runner.noise([PLAY_SEED])
play_old, play_new = runner.run([PLAY_OLD], play_start), runner.run([PLAY_NEW], play_start)
box = t.ones(64, 64, dtype=t.bool, device=device)
if PLAY_BOX is not None:
    top, left, height, width = PLAY_BOX
    box[:] = False
    box[top : top + height, left : left + width] = True
patched = t.where(box, play_old[PLAY_STEP], play_new[PLAY_STEP])
play_out = runner.run([PLAY_NEW], patched, first_step=PLAY_STEP)[-1]
utils.show_grid([runner.pictures(t.cat([play_old[-1], play_out, play_new[-1]]))], column_titles=["old prompt all the way", f"new prompt from step {PLAY_STEP}", "new prompt all the way"], size=2.6)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/play_switch.png" width="760">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>What we saw with the setting above</summary>

The bus is orange. That's neither the old word nor the new one, but what you'd get by mixing them. So after three steps *red* still has a pull. It just can't undo the yellow that is already there.

Our reader has only one word per picture, so it can't tell you this. In the counts above an orange bus is simply "not red". That's a reason to look at the pictures as well as at the curves.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A new colour mostly fails from step 3 on, and a new thing from about step 7. The colour goes first in all eight scenes.
- The same new word from three starts tells the explanations apart. At first the old word is in the way, a little later any picture is, and near the end too few steps are left.
- A score with only two choices gave pictures of nothing 0.56 on average. Let the reader say "nothing", and look at the pictures.
- "The new word loses" doesn't mean "the model has stopped listening". The orange bus shows that a late word can still pull.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ A planted circuit
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Going inside a step

So far you replaced the whole latent *between* two steps. A step is a pass through a network with many layers, so you can also ask *where in the network* a word does its work, and at which step. Then every patch has two coordinates, a layer and a time, and the sweep becomes a map.

Will such a map find the right place? On Stable Diffusion you couldn't check, because nobody knows the answer. So first build the tool on a model where we know it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The object world and a model with a planted answer

Our toy world is tiny: a 16 x 16 canvas with one coloured square or circle (red, green or blue) in one of four places, 24 images in all. The model is a small conv net that predicts the clean image from a noisy one, for each of eight denoising calls (call 8 is the noisiest, call 1 the last).
You wrote noising and sampling in 13.1, so here `make_schedule` and `q_sample` are given. Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) covers the resampling we use for error bars.

We **plant** the answer: the denoiser has four sites in a row, `early`, `concept`, `middle` and `late`, and at `concept` we write the shape-and-colour label, as a vector in the first four channels, only inside the object's mask.
You can also patch a fifth site, `latent`: the noisy image that the network reads at that call. (The sampler keeps its own copy of the noisy image, so this is a smaller patch than the one in Part 1, which replaced both.)
Only the write at `concept` takes the label directly. Later blocks can pass it on, and the noisy image can carry
traces from earlier calls. Will the patching sweep pick out the site we chose?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

labels = all_labels()
t.manual_seed(0)
planted = PlantedDenoiser()
losses = utils.train_denoiser(planted, steps=350, device=device, desc="training the planted denoiser")
planted.eval()
schedule = make_schedule(device=device)
print(f"loss at the start {np.mean(losses[:25]):.3f}, at the end {np.mean(losses[-25:]):.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">loss at the start 0.592, at the end 0.0148</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Caching and patching

To patch we need two things, an **activation cache** (what did the donor's run compute, at each layer and each call?) and a **hook** that overwrites part of an activation during the recipient's run.
A cached activation needs *two* coordinates, the layer and the denoising call: the same layer computes something different at call 8 and at call 1.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - cache activations by call and layer

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `register_activation_cache(model, cache)`.
It puts one forward hook on every layer in `model.layer_names` (the layer module is `model.patch_layer(name)`), and each time the layer runs, the hook stores a detached copy of its output in `cache.values[(cache.step, name)]`.
`cache.step` is set by the denoising loop before each call. Return the list of hook handles so they can be removed.

<details><summary>Hint</summary>

Bind the layer name inside the hook (a default argument) or every hook will save under the last name. `.detach().clone()` makes the copy a stand-alone tensor.

</details>

<details><summary>Expected output</summary>

`All tests in `test_register_activation_cache` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def register_activation_cache(model: nn.Module, cache: ActivationCache) -> list:
#     """Hook every layer in `model.layer_names` so each call saves a detached copy under (cache.step, layer name)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def register_activation_cache(model: nn.Module, cache: ActivationCache) -> list:
    """Hook every layer in `model.layer_names` so each call saves a detached copy under (cache.step, layer name)."""
    handles = []
    for name in model.layer_names:

        def save(_module, _inputs, output, layer_name=name):
            cache.values[(cache.step, layer_name)] = output.detach().clone()

        handles.append(model.patch_layer(name).register_forward_hook(save))
    return handles
# END SOLUTION
# HIDE
if MAIN:
    tests.test_register_activation_cache(register_activation_cache)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - replace part of an activation

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `make_activation_replacement_hook(donor, channels, mask)`, which returns a forward hook.
The hook replaces the chosen `channels` (all channels if `channels` is None) of the layer's output with the donor's, but only where `mask` is True (`mask` is [batch, H, W], or [H, W] for every image).
Everything else, and the donor itself, must stay exactly as it was: return a new tensor.

<details><summary>Hint</summary>

Clone the output, build a boolean selector of shape [batch, n_channels, H, W] from the mask, and use `t.where` on the chosen channels only.

</details>

<details><summary>Expected output</summary>

`All tests in `test_make_activation_replacement_hook` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def make_activation_replacement_hook(donor: Tensor, channels: Tensor | None, mask: Tensor):
#     """A forward hook that replaces `channels` of a layer's output with the donor's, inside `mask` only."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def make_activation_replacement_hook(donor: Tensor, channels: Tensor | None, mask: Tensor):
    """A forward hook that replaces `channels` of a layer's output with the donor's, inside `mask` only."""
    mask = mask.bool()
    if mask.ndim == 2:
        mask = mask[None]

    def replace(_module, _inputs, output):
        selected = t.arange(output.shape[1], device=output.device) if channels is None else channels.long().to(output.device)
        patched = output.clone()
        inside = mask.to(output.device)[:, None].expand(-1, len(selected), -1, -1)
        patched[:, selected] = t.where(inside, donor[:, selected].to(output), output[:, selected])
        return patched

    return replace
# END SOLUTION
# HIDE
if MAIN:
    tests.test_make_activation_replacement_hook(make_activation_replacement_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The denoising loop with one intervention

Each call, the model predicts the clean image from the current noisy one, and the **deterministic** update (DDIM, the same rule as in Part 1) moves to the next, less noisy state: from the prediction $\hat x_0$ we get $\hat\epsilon = (x_k - \sqrt{\bar\alpha_k}\hat x_0)/\sqrt{1-\bar\alpha_k}$ and then $x_{k-1} = \sqrt{\bar\alpha_{k-1}}\hat x_0 + \sqrt{1-\bar\alpha_{k-1}}\hat\epsilon$.
At the last call we simply return $\hat x_0$.
Determinism matters here: the clean, corrupt and patched runs start from the same noise and must differ only in the label or the patch.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the denoising loop

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Implement `denoise_trajectory(model, labels, noise, schedule, *, cache=None, patch=None)`.
Loop over calls 8, 7, ..., 1: call `model(x, steps, labels)` with `steps` filled with the call number (clamp the prediction to [-1, 1]), then apply the update above (at call 1 return the prediction).
If `cache` is given, register your cache hooks first, set `cache.step` before each call, and remove the hooks at the end.
If `patch` (an `ActivationPatch`) is given, install a replacement hook on `model.patch_layer(patch.layer)` for the call `patch.step` only, and remove it right after that call. Return the final image, clamped.
Put `@t.inference_mode()` above the function so no gradients are stored.

<details><summary>Hint</summary>

Use `try/finally` so hooks are removed even when something fails. `schedule.alpha_bars[k]` is $\bar\alpha_k$.

</details>

<details><summary>Expected output</summary>

`All tests in `test_denoise_trajectory` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.inference_mode()
# def denoise_trajectory(model, labels, noise, schedule, *, cache=None, patch=None):
#     """Deterministic sampling from `noise` in N_STEPS model calls, optionally caching activations or patching one call."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def denoise_trajectory(model, labels, noise, schedule, *, cache=None, patch=None):
    """Deterministic sampling from `noise` in N_STEPS model calls, optionally caching activations or patching one call."""
    x = noise.clone()
    handles = register_activation_cache(model, cache) if cache is not None else []
    try:
        for step in range(N_STEPS, 0, -1):
            steps = t.full((len(labels),), step, device=x.device, dtype=t.long)
            if cache is not None:
                cache.step = step
            patch_handle = None
            if patch is not None and step == patch.step:
                hook = make_activation_replacement_hook(patch.donor, patch.channels, patch.mask)
                patch_handle = model.patch_layer(patch.layer).register_forward_hook(hook)
            x0 = model(x, steps, labels).clamp(-1, 1)
            if patch_handle is not None:
                patch_handle.remove()
            if step == 1:
                x = x0
            else:
                a, a_prev = schedule.alpha_bars[step], schedule.alpha_bars[step - 1]
                eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
                x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    finally:
        for handle in handles:
            handle.remove()
    return x.clamp(-1, 1)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_denoise_trajectory(denoise_trajectory)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Measuring recovery

Our donor is a run with the **clean** label (say a red square at the top left), our recipient a run with the **corrupt** label (a blue circle at the bottom right), both from the same noise.
We patch the clean run's activation into the corrupt run *inside the clean object's region*, and ask how much of the clean object's pixels come back there.
Calibrate it like 1.4.1 does: recovery 0 is the unpatched corrupt run, 1 is the clean image, measured by squared error inside the region. We also report the RMS change outside the region, because a patch that rewrites the whole image is not localised.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - regional recovery

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `regional_causal_metric(clean, corrupt, patched, mask)` for batches of images [batch, 3, H, W] and masks [batch, H, W].
For each image return `recovery = (E_corrupt - E_patched) / E_corrupt`, where `E_x` is the sum of squared differences between `x` and `clean` inside the mask, and `outside_change`, the RMS difference between `patched` and `corrupt` over the pixels outside the mask.
Return the two as tensors of shape [batch].

<details><summary>Hint</summary>

Build `inside = mask[:, None].expand_as(clean).float()` and sum over dimensions 1, 2, 3 only, so each image keeps its own calibration.

</details>

<details><summary>Expected output</summary>

`All tests in `test_regional_causal_metric` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def regional_causal_metric(clean: Tensor, corrupt: Tensor, patched: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
#     """Per image: recovery (0 = the corrupt image, 1 = the clean one, inside the mask) and RMS change outside the mask."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def regional_causal_metric(clean: Tensor, corrupt: Tensor, patched: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Per image: recovery (0 = the corrupt image, 1 = the clean one, inside the mask) and RMS change outside the mask."""
    inside = mask[:, None].expand_as(clean).float()
    outside = 1 - inside
    corrupt_error = ((corrupt - clean).square() * inside).sum((1, 2, 3))
    patched_error = ((patched - clean).square() * inside).sum((1, 2, 3))
    recovery = (corrupt_error - patched_error) / corrupt_error.clamp_min(1e-8)
    outside_change = (((patched - corrupt).square() * outside).sum((1, 2, 3)) / outside.sum((1, 2, 3)).clamp_min(1)).sqrt()
    return recovery, outside_change
# END SOLUTION
# HIDE
if MAIN:
    tests.test_regional_causal_metric(regional_causal_metric)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The sweep

Patch one layer at one call per run, from the clean run into the corrupt run. Sweep all combinations
over a batch of pairs that differ in shape, colour and place. That gives a heat map of recovery by layer
and call. Use the site with the highest mean recovery as the starting point for the controls.

- **wrong region** moves the patch but keeps the scoring region fixed
- **wrong time** moves both the donor and the intervention to the mirror call (9 minus the best call)
- **shuffled donor** takes its activations from a run with different labels
- **unpatched** and **pixel copy** give the reference values of 0 and 1.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - sweep every layer and call

> ```yaml
> Difficulty: 🔴🔴🔴🔴🔴
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30-35 minutes on this exercise.
> ```

Implement `causal_patch_sweep(model, clean_labels, corrupt_labels, noise, schedule)`.
Use `render_object_world(clean_labels)` for the target image and scoring mask. Run the clean model to
cache donor activations. Use the unpatched corrupt run as the baseline. For every layer in `model.layer_names`
and every call from 1 to 8, copy all channels inside the target mask into the corrupt run.

Return a dict with these entries, keeping all result tensors on the CPU for plotting.

- `"recovery"` and `"outside"` each have shape `[layers, 8, batch]`.
- `"best"` is the `(layer, call)` with the highest mean recovery over pairs.
- `"controls"` maps `unpatched`, `wrong_region`, `wrong_time`, `shuffled_donor` and `pixel_copy` to per-image
  recoveries. For `wrong_region`, roll the patch mask by half its size along both axes. For `shuffled_donor`,
  build a new cache with `clean_labels.roll(1, 0)`. For `pixel_copy`, copy the rendered target inside its mask.

Compute the controls only after you know which site won the sweep.

<details><summary>Hint</summary>

Which steps repeat for every patch, including the controls? Try an inner function. Call 1 goes in column 0.

</details>

<details><summary>Expected output</summary>

``All tests in `test_causal_patch_sweep` passed!``

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def causal_patch_sweep(model, clean_labels, corrupt_labels, noise, schedule):
#     """Patch every (layer, call) from the clean run into the corrupt one, then run the controls at the best place."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def causal_patch_sweep(model, clean_labels, corrupt_labels, noise, schedule):
    """Patch every (layer, call) from the clean run into the corrupt one, then run the controls at the best place."""
    clean_image, mask = render_object_world(clean_labels)
    clean_cache = ActivationCache()
    denoise_trajectory(model, clean_labels, noise, schedule, cache=clean_cache)
    corrupt_image = denoise_trajectory(model, corrupt_labels, noise, schedule)

    def patched_recovery(layer, step, donor_cache=clean_cache, patch_mask=mask):
        patch = ActivationPatch(layer, step, donor_cache.values[(step, layer)], patch_mask)
        image = denoise_trajectory(model, corrupt_labels, noise, schedule, patch=patch)
        return regional_causal_metric(clean_image, corrupt_image, image, mask)

    layers = model.layer_names
    recovery = t.zeros(len(layers), N_STEPS, len(noise))
    outside = t.zeros_like(recovery)
    for i, layer in enumerate(layers):
        for step in range(1, N_STEPS + 1):
            r, o = patched_recovery(layer, step)
            recovery[i, step - 1], outside[i, step - 1] = r.cpu(), o.cpu()
    best_i, best_k = divmod(int(recovery.mean(-1).argmax()), N_STEPS)
    best = (layers[best_i], best_k + 1)
    layer, step = best
    shuffled_cache = ActivationCache()
    denoise_trajectory(model, clean_labels.roll(1, 0), noise, schedule, cache=shuffled_cache)
    pixel_copy = corrupt_image.clone()
    inside = mask[:, None].expand_as(pixel_copy)
    pixel_copy[inside] = clean_image[inside]
    controls = {
        "unpatched": regional_causal_metric(clean_image, corrupt_image, corrupt_image, mask)[0],
        "wrong_region": patched_recovery(layer, step, patch_mask=mask.roll((IMAGE_SIZE // 2, IMAGE_SIZE // 2), (-2, -1)))[0],
        "wrong_time": patched_recovery(layer, N_STEPS + 1 - step)[0],
        "shuffled_donor": patched_recovery(layer, step, donor_cache=shuffled_cache)[0],
        "pixel_copy": regional_causal_metric(clean_image, corrupt_image, pixel_copy, mask)[0],
    }
    return {"recovery": recovery, "outside": outside, "best": best, "controls": {k: v.cpu() for k, v in controls.items()}}
# END SOLUTION
# HIDE
if MAIN:
    tests.test_causal_patch_sweep(causal_patch_sweep, denoise_trajectory, regional_causal_metric)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the model denoises in eight calls, from call 8 (noisiest) to call 1 (the final answer). Patch the planted concept site from the clean run into the corrupt run at one call.
In Stable Diffusion the first few steps settled the most. At which call will this patch give the largest recovery, and roughly how much of the error will it remove there: 10%, 50% or 90%?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

clean_labels, corrupt_labels, toy_noise = (x.to(device) for x in toy_pairs(24, seed=0))
planted_result = causal_patch_sweep(planted, clean_labels, corrupt_labels, toy_noise, schedule)
utils.plot_toy_sweep(planted_result, PlantedDenoiser.layer_names, "planted toy")
layer, step = planted_result["best"]
best = planted_result["recovery"][PlantedDenoiser.layer_names.index(layer), step - 1]
print(f"best place: layer {layer!r}, call {step}: mean recovery {best.mean():.3f}, outside change {planted_result['outside'][PlantedDenoiser.layer_names.index(layer), step - 1].mean():.3f}")
rest = planted_result["recovery"].clone()
rest[PlantedDenoiser.layer_names.index(layer), step - 1] = float("nan")
print(f"mean recovery at every other (layer, call) combined: {np.nanmean(rest.numpy()):.3f}; calls 2 to 8 at {layer!r}: {planted_result['recovery'][PlantedDenoiser.layer_names.index(layer), 1:].mean():.3f}")
print("controls (mean over pairs):", {k: round(float(v.mean()), 3) for k, v in planted_result["controls"].items()})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/planted_sweep.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">best place: layer 'concept', call 1: mean recovery 0.983, outside change 0.058
mean recovery at every other (layer, call) combined: 0.065; calls 2 to 8 at 'concept': 0.009
controls (mean over pairs): {'unpatched': 0.0, 'wrong_region': 0.0, 'wrong_time': 0.0, 'shuffled_donor': -0.037, 'pixel_copy': 1.0}</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - how sharply does recovery pick out the planted site? Compare the other layers at the same call.

<details><summary>Answer</summary>

The largest mean recovery is 0.983 at `concept` on the last call (call 1). The next two blocks,
`middle` and `late`, also recover about 0.95 there. Even `latent` and `early` recover about 0.2.
At `concept` the mean *across* calls 2 to 8 is 0.009. Individual calls can exceed that mean.

At this site the outside change is 0.058 RMS. Moving the patch to the wrong region, moving it to
call 8 or shuffling the donor gives mean recoveries of 0.000, 0.000 and −0.037 respectively.
The unpatched baseline scores 0 and copying the target pixels scores 1.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At `concept` the first four channels receive the label vector. If patching localizes, those four channels should matter much more than others. But *how much* more is enough? One other set of four tells you little, because you might pick a lucky or an unlucky one. The model has only 12 channels, so we can try **all 70** sets of four that avoid the planted ones.

**Make a prediction first:** the planted four recover some share of the error. What will the average set of four others recover: nothing, a tenth, or a half as much?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

cache = ActivationCache()
denoise_trajectory(planted, clean_labels, toy_noise, schedule, cache=cache)
clean_image, target_mask = render_object_world(clean_labels)
corrupt_image = denoise_trajectory(planted, corrupt_labels, toy_noise, schedule)

def recovery_with_channels(channels) -> float:
    """Mean recovery when only these channels of the planted site are patched at the last call."""
    patch = ActivationPatch("concept", 1, cache.values[(1, "concept")], target_mask, None if channels is None else t.tensor(channels))
    image = denoise_trajectory(planted, corrupt_labels, toy_noise, schedule, patch=patch)
    return float(regional_causal_metric(clean_image, corrupt_image, image, target_mask)[0].mean())

others = {channels: recovery_with_channels(channels) for channels in itertools.combinations(range(4, 12), 4)}
print(f"all 12 channels:        recovery {recovery_with_channels(None):.3f}")
print(f"the planted 4 (0 to 3): recovery {recovery_with_channels((0, 1, 2, 3)):.3f}")
print(f"4 others, {len(others)} sets:    recovery {np.mean(list(others.values())):.3f} on average, {max(others.values()):.3f} for the best set {max(others, key=others.get)}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">all 12 channels:        recovery 0.983
the planted 4 (0 to 3): recovery 0.813
4 others, 70 sets:    recovery 0.179 on average, 0.321 for the best set (6, 8, 9, 10)</pre>

</details>

##### Question - why isn't the recovery of the other sets zero?

<details><summary>Answer</summary>

The label is written only into the planted four, but the other eight channels aren't empty. They hold what `early` made of the noisy image, and at the last call the clean run's noisy image already shows the clean object. So a patch of these channels brings in a trace of the *canvas*, not of the label.
The size fits: patching `latent` or `early` at this call also recovers about 0.2, and the 70 sets give 0.18 on average.

What matters is the gap. The planted four recover 0.81, and the best of the 70 other sets 0.32.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - the toy

Change the layer, the call, the channels or the mask and predict whether the patch recovers the target before you run it. Try `"latent"` at call 1 (the noisy image going in), a call far from 1, and a mask shifted by `PLAY_SHIFT`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_LAYER, PLAY_STEP, PLAY_CHANNELS, PLAY_SHIFT = "concept", 1, None, (0, 0)  # change these
play_mask = target_mask.roll(PLAY_SHIFT, (-2, -1))
play_patch = ActivationPatch(PLAY_LAYER, PLAY_STEP, cache.values[(PLAY_STEP, PLAY_LAYER)], play_mask, PLAY_CHANNELS)
play_image = denoise_trajectory(planted, corrupt_labels, toy_noise, schedule, patch=play_patch)
recovery, outside = regional_causal_metric(clean_image, corrupt_image, play_image, target_mask)
print(f"{PLAY_LAYER!r} at call {PLAY_STEP}, shift {PLAY_SHIFT}: recovery {recovery.mean():.3f}, outside change {outside.mean():.3f}")
fig, axes = plt.subplots(1, 3, figsize=(7, 2.5))
for ax, image, title in zip(axes, (clean_image[0], corrupt_image[0], play_image[0]), ("donor (clean)", "recipient (corrupt)", "patched")):
    ax.imshow(utils.to_image(image))
    ax.set_title(title)
    ax.axis("off")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_play.png" width="500">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">'concept' at call 1, shift (0, 0): recovery 0.983, outside change 0.058</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The same patching on a model we didn't plant anything in

Now a model whose answer we don't know. `UnplantedDenoiser` has the same job on the same 24 images, but the label and the call enter every one of its four blocks through feature-wise modulation (a learned scale and shift of the features), so there's no `concept` site to find.
We train it for 350 steps (a few seconds) and run *your* `causal_patch_sweep` on it, unchanged.

**Make a prediction first:** without a planted site, which call will give the highest recovery? How large a gap do you expect between the best two layers there?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t.manual_seed(0)
unplanted = UnplantedDenoiser()
losses = utils.train_denoiser(unplanted, steps=350, device=device, desc="training the unplanted denoiser")
unplanted_result = causal_patch_sweep(unplanted, clean_labels, corrupt_labels, toy_noise, schedule)
utils.plot_toy_sweep(unplanted_result, UnplantedDenoiser.layer_names, "unplanted model")
layer, step = unplanted_result["best"]
index = UnplantedDenoiser.layer_names.index(layer)
print(f"loss at the end {np.mean(losses[-25:]):.4f}; best place: layer {layer!r}, call {step}: mean recovery {unplanted_result['recovery'][index, step - 1].mean():.3f}")
print("mean recovery by layer at call 1:", {name: round(float(unplanted_result["recovery"][i, 0].mean()), 3) for i, name in enumerate(UnplantedDenoiser.layer_names)})
print(f"mean recovery at calls 2 to 8, all layers: {unplanted_result['recovery'][:, 1:].mean():.3f}")
print("controls (mean over pairs):", {k: round(float(v.mean()), 3) for k, v in unplanted_result["controls"].items()})
cache2 = ActivationCache()
denoise_trajectory(unplanted, clean_labels, toy_noise, schedule, cache=cache2)
corrupt2 = denoise_trajectory(unplanted, corrupt_labels, toy_noise, schedule)
for name, channels in {"first 12 channels": t.arange(12), "last 12 channels": t.arange(12, 24)}.items():
    patch = ActivationPatch(layer, step, cache2.values[(step, layer)], target_mask, channels)
    image = denoise_trajectory(unplanted, corrupt_labels, toy_noise, schedule, patch=patch)
    print(f"{name:>17} at {layer!r}, call {step}: recovery {regional_causal_metric(clean_image, corrupt2, image, target_mask)[0].mean():.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/unplanted_sweep.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">loss at the end 0.0112; best place: layer 'block4', call 1: mean recovery 0.806
mean recovery by layer at call 1: {'latent': 0.039, 'block1': 0.587, 'block2': 0.674, 'block3': 0.805, 'block4': 0.806}
mean recovery at calls 2 to 8, all layers: 0.002
controls (mean over pairs): {'unpatched': 0.0, 'wrong_region': 0.002, 'wrong_time': 0.002, 'shuffled_donor': 0.042, 'pixel_copy': 1.0}
first 12 channels at 'block4', call 1: recovery 0.469
 last 12 channels at 'block4', call 1: recovery 0.565</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

At the last call mean recovery rises from 0.04 at `latent` to 0.59 at `block1` and 0.67 at `block2`.
The two deepest blocks are almost tied, with 0.805 at `block3` and 0.806 at `block4`. Earlier calls average
0.002 across layers. The wrong-region, wrong-time and shuffled-donor controls give 0.002, 0.002 and 0.042.

Patching only the first 12 of `block4`'s 24 channels recovers 0.47 and only the last 12 recovers 0.57.
Both halves can move the output. This split can't tell us how many channels within each half do the work.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - in Stable Diffusion a colour was settled within the first few steps. These toys listen to the label until the very last call. What is different?

<details><summary>Answer</summary>

One difference is how much the words leave open. A toy label names the shape, the colour and the place, and that is all there is to know about one of the 24 images. So at every call, even the last, the toy can draw the whole answer from the label alone, whatever is on the canvas.
"A photo of a red car on a beach" fits endless pictures. Which car, where it stands and how the light falls are written nowhere but in the latent. So Stable Diffusion has to go on with what is already there.

This is an explanation that fits, not one we tested: the two models also differ in size, in data and in guidance. The Bonus has an experiment for it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- An activation is identified by a layer *and* a denoising call. A patch needs both, plus a region, and a recovery needs its two ends (0 = recipient, 1 = donor).
- The highest mean recovery was at `concept` on call 1, where we planted the label. Both blocks after it came close at the same call. So the map finds the place from which the label travels on, and it can't tell the place from its road.
- The four planted channels recovered 0.81, and none of the 70 other sets of four came above 0.32. The others weren't at zero, because they carry a trace of the canvas.
- In the model without a planted site the two deepest blocks were almost tied. A map can have a clear best *time* and no clear best *place*.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ One block of the UNet
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Back to the real model, inside a step

The toy's map was over (layer, call). Stable Diffusion's UNet has nine blocks: four that go *down* to a coarse grid, one in the *middle*, and four that go *up* again to full size. A coarse grid has one cell for a large part of the picture, a fine grid has one for every few pixels.
On the way up each block also gets values straight from the matching down block, through **skip connections**. We'll look at seven of the nine.

| name | down 2 | down 3 | mid | up 1 | up 2 | up 3 | up 4 |
|---|---|---|---|---|---|---|---|
| grid it works on | 32 x 32 | 16 x 16 | 8 x 8 | 8 x 8 | 16 x 16 | 32 x 32 | 64 x 64 |
| looks at the prompt? | yes | yes | yes | no | yes | yes | yes |

We'll **hold** one block for a whole run: at every step its output is the one from the old prompt's run, while all other blocks hear the new prompt. If the old word still shows in the picture, that block's output was enough to carry it. (For a down block we hold what it sends *down*. What it sends across through its skips still comes from the new prompt.)

To hold a block you need the donor's values at every step. You could store them all, as in Part 3, but at Stable Diffusion's sizes that fills the GPU. There's a neater way. Put the donor and all recipients into **one batch**. Then the donor's values are already there, in row 0 of every block's output, and the hook only copies rows.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a patch inside a batch

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `copy_donor_hook(row, n)`, which returns a forward hook for a UNet block. The batch holds `n` pictures, and picture 0 is the donor. Your `denoise_sd` gives the UNet every picture twice, so a block's output has `2n` rows: first the `n` pictures under the empty prompt, then the same `n` under their real prompts.

The hook overwrites picture `row` with the donor's values, in both halves, and leaves all other rows as they are. Return a new tensor. Down blocks return a tuple: patch its first item and keep the rest.

<details><summary>Hint</summary>

In which row of the second half is picture 0? And picture `row`?

</details>

<details><summary>Expected output</summary>

`All tests in `test_copy_donor_hook` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def copy_donor_hook(row: int, n: int):
#     """A forward hook that gives picture `row` the block output of picture 0, for the empty-prompt and the real-prompt half."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def copy_donor_hook(row: int, n: int):
    """A forward hook that gives picture `row` the block output of picture 0, for the empty-prompt and the real-prompt half."""

    def copy(_module, _inputs, output):
        hidden = (output[0] if isinstance(output, tuple) else output).clone()
        hidden[row], hidden[n + row] = hidden[0], hidden[n]
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    return copy
# END SOLUTION
# HIDE
if MAIN:
    tests.test_copy_donor_hook(copy_donor_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** which single block, held at the old prompt's values, brings back the old *thing*? And which one brings back the old *colour*? One of the seven results is fixed before you run anything. Which one, and why?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

unet = pipe.unet
BLOCKS = {"down 2": unet.down_blocks[1], "down 3": unet.down_blocks[2], "mid": unet.mid_block, "up 1": unet.up_blocks[0], "up 2": unet.up_blocks[1], "up 3": unet.up_blocks[2], "up 4": unet.up_blocks[3]}
wide = utils.Runner(pipe, denoise_sd, batch_size=len(BLOCKS) + 1)  # the donor and one recipient per block

def hold_each_block(swap) -> Tensor:
    """Finished latents [1 + blocks, 4, 64, 64]: the old prompt's run, then the new prompt's run with one block held."""
    n = len(BLOCKS) + 1
    handles = [block.register_forward_hook(copy_donor_hook(row, n)) for row, block in enumerate(BLOCKS.values(), start=1)]
    try:
        return wide.run([swap.old_prompt] + [swap.new_prompt] * len(BLOCKS), wide.noise([swap.seed]).expand(n, -1, -1, -1))[-1]
    finally:
        for handle in handles:
            handle.remove()

one_way = [i for i in trusted if i % 2 == 0]  # one direction of every trusted swap
held = {i: hold_each_block(swaps[i]) for i in tqdm(one_way, desc="holding blocks")}
rows = []
for i in one_way:
    for name, picture in zip(BLOCKS, runner.pictures(held[i][1:])):
        word = read_words(clip_model, clip_processor, [picture], swaps[i].sentences)[0]
        rows.append({"swap": swaps[i].kind, "block": name, "shows old": word == swaps[i].old, "shows new": word == swaps[i].new})
blocks_table = pd.DataFrame(rows).groupby(["swap", "block"], sort=False)[["shows old", "shows new"]].mean().unstack("block").swaplevel(axis=1)
print(blocks_table.stack(0, future_stack=True)[["shows old", "shows new"]].reindex(BLOCKS, level=1).round(2).to_string())
EXAMPLES = [i for scene in (7, 3) for i in one_way if swaps[i].scene == scene]  # two scenes in which it's easy to see
utils.show_grid(
    [runner.pictures(t.cat([held[i], new_states[-1, i][None]])) for i in EXAMPLES], row_titles=[swaps[i].name for i in EXAMPLES],
    column_titles=["old prompt", *[f"{name} held" for name in BLOCKS], "new prompt"], title="The new prompt's run, with one block held at the old prompt's values",
)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/held_blocks.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">               shows old  shows new
swap   block                       
colour down 2       0.12       0.88
       down 3       0.00       1.00
       mid          0.00       1.00
       up 1         0.00       1.00
       up 2         0.75       0.12
       up 3         1.00       0.00
       up 4         1.00       0.00
thing  down 2       0.62       0.25
       down 3       0.12       0.75
       mid          0.62       0.25
       up 1         0.62       0.25
       up 2         1.00       0.00
       up 3         1.00       0.00
       up 4         1.00       0.00</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Answer</summary>

The fixed one is **up 4**. After it only a last small layer turns its output into the noise prediction. So if up 4's output is the donor's, the prediction is the donor's too, at every step, and you get the donor's picture. It tells you nothing about Stable Diffusion, but it shows that your hook works.

Now look at the middle block, in the two bus rows. For *red -> green* you get the same double-decker in the same place, painted green and white. For *bus -> car* you still get a bus.
The table says the same over eight scenes: with the middle block held, the reader finds the old thing in 5 of 8 pictures and the old colour in none. The next block, up 1, gives the same two numbers. It never looks at the prompt itself, so it mostly hands on what the middle sent.
So the coarse blocks carry *what is there and where*, and they hardly carry its colour. The colour comes along from up 2 on (6 of 8), and from up 3 on it always does.

Two warnings. Look at the row for *down 2*, where the reader finds the old thing in 5 of 8 pictures: several of them are broken mixtures that merely resemble the old thing more than the new one. A share is only as good as the pictures behind it.
And eight scenes are few. "None against 5 of 8" is worth believing, "5 against 6" isn't.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- To patch between two runs you don't have to store the donor. Put both into one batch and copy its row.
- Holding the UNet's coarsest blocks at the old prompt kept the old thing in most scenes and the old colour in none. The colour is carried by the blocks on the way back up to a fine grid.
- "Held block, old word shows" means that this block's output was *enough*. It doesn't mean that the word was read there, or that no other block carries it too.

## What supports what

| We say | because |
|---|---|
| three early steps of a colour usually beat 17 later ones | at step 3 the new colour won in 0.31 of the pictures, over eight scenes and both directions |
| the colour is settled before the thing | same scenes, same static: 4.0 steps earlier (3.2 to 4.9), in all eight |
| at steps 3 and 4 it's the old colour that is in the way | from the filler's latent the new colour won in 0.88 and 0.81 |
| the prompt could still bring in a colour at step 6 | from static the new colour won in 0.94 |
| the coarse blocks carry the thing more than the colour | with the middle held: the old thing in 5 of 8, the old colour in 0 of 8 |

And one sentence that you'd like to write but can't: "after step 4 the model ignores the colour word". You only know that the new word doesn't *win*. The Bonus shows how to find out.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 🎯 Held-out Quiz
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You've swapped words in Stable Diffusion, wiped its latents, and mapped two toy models. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 14 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Q2 to Q5 use the colour swaps of Part 2 that the reader could be trusted on, with the same static, and the same reader with its ten colours and "nothing". Every answer is a share of those pictures.
From Part 2 you know how often the new colour wins when it takes over from the old one (guidance 7.5, 20 steps): 0.94 at step 1, 0.56 at step 2, 0.31 at step 3 and 0.19 at step 4. At step 4 the old colour still shows in 0.62 of them.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Only the last call &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 3 you swept all eight calls of the planted toy, patching one layer at one call.

**This question changes.** No patch. The toy hears the *clean* label for calls 8 to 2 and the *corrupt* label only for call 1, the last one. That's the prompt swap of Part 1, at the last possible moment.

```diff
- x0 = model(x, steps, clean_labels)
+ x0 = model(x, steps, clean_labels if step > 1 else corrupt_labels)
```

**How much of the clean object do we recover in its region?** The scale is the same as in Part 3: 0 is the run with the corrupt label at every call, 1 is the clean image. Mean over the 24 pairs, then the median of three models trained with seeds 0, 1 and 2.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.35 | 0.35 to 0.65 | 0.65 to 0.9 | 0.9 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. The old word leaves, and nobody follows &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 the new colour took over at step 4.

**This question changes.** After four steps of the old colour, the run goes on with the filler prompt ("a *nice* car"), so no other colour competes.

```diff
- run(new_prompts, old_states[4], first_step=4)
+ run(filler_prompts, old_states[4], first_step=4)
```

**In which share of the pictures does the reader find the old colour?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.45 | 0.45 to 0.75 | 0.75 to 0.9 | 0.9 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Forty steps &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** All your runs took 20 steps from static to picture.

**This question changes.** The same way from static to picture is cut into 40 smaller steps. The new colour takes over at step 4 of 40.

```diff
- run(new_prompts, old_states[4], first_step=4)
+ run(new_prompts, old_states_40[4], first_step=4, n_steps=40)
```

**In which share of the pictures does the reader find the new colour?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.3 | 0.3 to 0.7 | 0.7 to 0.9 | 0.9 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. When does the word have to be there? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** You swapped a word once and never took it back.

**This question changes.** The prompt says "nice" for the whole run, except for one window in which it names the colour.

- **A:** the colour word in steps 0 to 2 (3 steps)
- **B:** the colour word in steps 3 to 5 (3 steps)
- **C:** the colour word in steps 6 to 19 (14 steps)

```diff
- run(filler_prompts, start)
+ the same, with the colour word in one window of steps
```

**Rank the three runs by the share of pictures in which the reader finds that colour, lowest to highest**, for example `C < B = A`, with `=` for two within 0.1 of each other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Weaker guidance &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Every run used guidance 7.5, which pushes the picture hard towards the prompt.

**This question changes.** Guidance 3 for the whole run, for the old colour and for the new one. The new colour takes over at step 3.

```diff
- run(new_prompts, old_states[3], first_step=3)
+ run(new_prompts, old_states_g3[3], first_step=3, guidance=3.0)
```

**In which share of the pictures does the reader find the new colour?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.06 | 0.06 to 0.15 | 0.15 to 0.25 | 0.25 to 0.55 | 0.55 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Fill in every answer before you open any Reveal below.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # e.g. "C < B = A", from lowest to highest
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("b", points=2),
    "Q2": Interval("e", points=3),
    "Q3": Interval("c", points=3),
    "Q4": Ranking("C < B < A"),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details><summary>Q1 - Only the last call: open after you have answered</summary>

**Answer: b.** Recovery is 0.17 (three models: 0.26, 0.17 and 0.07, so a "below 0.1" was a near miss).

**What a good mental model would have said.** Seven of eight calls heard the clean label, and yet most of the clean object is gone. The toy draws its answer anew at every call, and the last call's drawing is the picture you get. The rest comes from the canvas, which still shows the clean object when the last call begins.
Your sweep had this number: patching only `latent` at call 1 recovers about the same.

**If you said d or e,** you counted calls. That's right for a model that only touches up what is there.

</details>

<details><summary>Q2 - The old word leaves, and nobody follows: open after you have answered</summary>

**Answer: e.** The old colour shows in all 16 pictures. When the new colour followed, it was 0.62.

**What a good mental model would have said.** After four steps the colour is in the latent, and the model goes on with what is there. "Nice" doesn't ask for another colour, so nothing works against it. The runs in which the old colour got lost in Part 2 were lost to the *new* word, not to time.

**If you said b or c,** you may have thought of the word as a force that has to keep pushing. Here it's more like a mark on the canvas.

</details>

<details><summary>Q3 - Forty steps: open after you have answered</summary>

**Answer: c.** The new colour shows in 0.38 of the pictures.

**What a good mental model would have said.** Step 4 of 40 is a tenth of the way, and so is step 2 of 20, where you measured 0.56. Step 4 of 20 is a fifth of the way, and there you measured 0.19. So you should expect clearly more than 0.19.
The result lies *between* the two. The share of the way matters, and the number of steps with the old word may matter as well. With 16 pictures we can't say how much.

**If you said b,** you counted steps and forgot that each of them is only half as long.

</details>

<details><summary>Q4 - When does the word have to be there? Open after you have answered</summary>

**Answer: C < B < A.** The colour shows in 1.00 (A, steps 0 to 2), 0.63 (B, steps 3 to 5) and 0.44 (C, steps 6 to 19) of the pictures. Without any colour word it's 0.19, by luck.

**What a good mental model would have said.** Three early steps beat fourteen late ones. You had C already: "nice" for six steps and then a colour is the filler start at step 6 in your own table. A follows from the strip, where two steps of *red* were enough. B lies between.

**If you put C highest,** you counted steps again.

</details>

<details><summary>Q5 - Weaker guidance: open after you have answered</summary>

**Answer: d.** The new colour shows in 0.44 of the pictures. At guidance 7.5 it was 0.31.

**What a good mental model would have said.** Guidance weakens *both* words: the old one leaves a fainter mark in the first three steps, and the new one has less force against it afterwards. The two roughly cancel. 0.44 against 0.31 is a difference of two pictures in 16, too few to call it a change.

**If you said a or b,** you thought only of the new word, and **if you said e,** only of the old one.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q2 is the cheapest: it goes on from states that you have already saved. Change the step, or look at the pictures with `utils.show_grid`.

```python
picked = used["colour"]
latents = runner.run([swaps[i].filler_prompt for i in picked], old_states[4, picked], first_step=4)[-1]
print([(swaps[i].old, read_words(clip_model, clip_processor, [p], swaps[i].sentences)[0]) for i, p in zip(picked, runner.pictures(latents))])
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right

def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]

started = time.perf_counter()
# Q1: the toy hears the clean label until the last call, three models
@t.inference_mode()
def toy_swap(model, first_labels, last_labels, noise, calls_with_first: int) -> Tensor:
    """The toy's sampler with one label for the first calls and another one after that."""
    x = noise.clone()
    for i, step in enumerate(range(N_STEPS, 0, -1)):
        labels = first_labels if i < calls_with_first else last_labels
        x0 = model(x, t.full((len(labels),), step, device=x.device), labels).clamp(-1, 1)
        if step == 1:
            return x0
        a, a_prev = schedule.alpha_bars[step], schedule.alpha_bars[step - 1]
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * (x - a.sqrt() * x0) / (1 - a).sqrt()

q1_values = []
for seed in (0, 1, 2):
    t.manual_seed(seed)
    model = PlantedDenoiser()
    utils.train_denoiser(model, steps=350, device=device, seed=seed, desc=f"Q1 seed {seed}")
    all_corrupt, last_corrupt = (toy_swap(model, clean_labels, corrupt_labels, toy_noise, calls) for calls in (0, N_STEPS - 1))
    q1_values.append(float(regional_causal_metric(clean_image, all_corrupt, last_corrupt, target_mask)[0].mean()))
q1_value = float(np.median(q1_values))
print(f"Q1: recovery of the clean object, seeds 0-2: {[round(v, 3) for v in q1_values]}; median {q1_value:.3f}")

picked = used["colour"]
old_prompts, new_prompts_q, filler_prompts = ([getattr(swaps[i], which) for i in picked] for which in ("old_prompt", "new_prompt", "filler_prompt"))
quiz_start = runner.noise([swaps[i].seed for i in picked])

def share(latents: Tensor, which: str) -> float:
    """The share of these pictures in which the reader finds the swap's old or new colour."""
    words = [read_words(clip_model, clip_processor, [p], swaps[i].sentences)[0] for i, p in zip(picked, runner.pictures(latents))]
    return float(np.mean([word == getattr(swaps[i], which) for i, word in zip(picked, words)]))

q2_value = share(runner.run(filler_prompts, old_states[4, picked], first_step=4)[-1], "old")
print(f"Q2: old colour for 4 steps, then the filler: {q2_value:.3f} show the old colour")
old_40 = runner.run(old_prompts, quiz_start, n_steps=40)
q3_value = share(runner.run(new_prompts_q, old_40[4], first_step=4, n_steps=40)[-1], "new")
print(f"Q3: 40 steps, new colour from step 4: {q3_value:.3f} show the new colour (never switched: {share(old_40[-1], 'old'):.3f} show the old one)")
middle = runner.run(old_prompts, filler_states[3, picked], first_step=3)[3]
q4_values = {
    "A": share(runner.run(filler_prompts, old_states[3, picked], first_step=3)[-1], "old"),
    "B": share(runner.run(filler_prompts, middle, first_step=6)[-1], "old"),
    "C": share(runner.run(old_prompts, filler_states[6, picked], first_step=6)[-1], "old"),
}
q4_never = share(filler_states[-1, picked], "old")
print(f"Q4: colour word in steps 0-2 (A), 3-5 (B), 6-19 (C): { {k: round(v, 3) for k, v in q4_values.items()} }; never: {q4_never:.3f}")
old_g3 = runner.run(old_prompts, quiz_start, guidance=3.0)
q5_value = share(runner.run(new_prompts_q, old_g3[3], first_step=3, guidance=3.0)[-1], "new")
print(f"Q5: guidance 3, new colour from step 3: {q5_value:.3f} show the new colour (never switched: {share(old_g3[-1], 'old'):.3f} show the old one)")
print(f"key runs took {time.perf_counter() - started:.0f} s")

by_step = dict(zip(SWITCH_STEPS, shows_new["colour"]["old"].mean(0)))
panels = [
    ("Q1: toy, recovery of the clean object", {"clean label\nat every call": 1.0, "corrupt label\nonly at call 1": q1_value}),
    ("Q2: shows the old colour", {"then the new\ncolour (Part 2)": float(np.mean([reads[4]["old"][i] == swaps[i].old for i in picked])), "then the filler": q2_value}),
    ("Q3: shows the new colour", {"step 2 of 20\n(Part 2)": by_step[2], "step 4 of 40": q3_value, "step 4 of 20\n(Part 2)": by_step[4]}),
    ("Q4: shows the colour", {"never": q4_never, "A: 0-2": q4_values["A"], "B: 3-5": q4_values["B"], "C: 6-19": q4_values["C"]}),
    ("Q5: shows the new colour, step 3", {"guidance 7.5\n(Part 2)": by_step[3], "guidance 3": q5_value}),
]
fig, axes = plt.subplots(1, 5, figsize=(17, 3.2), constrained_layout=True)
for ax, (title, bars) in zip(axes, panels):
    ax.bar(list(bars), list(bars.values()), color=["tab:blue" if "(Part 2)" not in name and name not in ("never", "clean label\nat every call") else "tab:gray" for name in bars])
    ax.set(title=title, ylim=(0, 1.05))
    ax.tick_params(axis="x", labelsize=7)
axes[0].set_ylabel("recovery or share of pictures")
plt.show()

# The written key must match what these runs produced.
EDGES = {"Q1": [0.1, 0.35, 0.65, 0.9], "Q2": [0.2, 0.45, 0.75, 0.9], "Q3": [0.1, 0.3, 0.7, 0.9], "Q5": [0.06, 0.15, 0.25, 0.55]}
EPS = 0.1
for name, value in {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q5": q5_value}.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert Ranking.from_values(q4_values, eps=EPS).key_text == quiz.questions["Q4"].key_text, f"Q4: the key says {quiz.questions['Q4'].key_text}, the runs say {Ranking.from_values(q4_values, eps=EPS).key_text}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
if t.cuda.is_available():
    print(f"This whole run: {runner.steps_run + wide.steps_run:,} denoising steps of Stable Diffusion, peak GPU memory {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1200">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: recovery of the clean object, seeds 0-2: [0.256, 0.169, 0.071]; median 0.169
Q2: old colour for 4 steps, then the filler: 1.000 show the old colour
Q3: 40 steps, new colour from step 4: 0.375 show the new colour (never switched: 1.000 show the old one)
Q4: colour word in steps 0-2 (A), 3-5 (B), 6-19 (C): {'A': 1.0, 'B': 0.625, 'C': 0.438}; never: 0.188
Q5: guidance 3, new colour from step 3: 0.438 show the new colour (never switched: 0.938 show the old one)
key runs took 209 s
The key matches the runs: {'Q1': 'b', 'Q2': 'e', 'Q3': 'c', 'Q4': 'C &lt; B &lt; A', 'Q5': 'd'}
This whole run: 17,347 denoising steps of Stable Diffusion, peak GPU memory 4.2 GiB</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

One panel per question. Blue bars are the new runs, and gray bars are numbers for comparison from the lesson. Q1 is the toy's recovery of the clean object. All other bars are shares of pictures.

</details>

## What this quiz tested

| Question | The idea behind it |
|---|---|
| Q1 | a model that redraws everything at each call listens to the last label |
| Q2 | once a colour is in the latent, it needs no more support from the prompt |
| Q3 | the way from static to picture matters, not only the number of steps |
| Q4 | early steps count for more than late ones |
| Q5 | a change that weakens both sides needn't change who wins |

If Q3 or Q4 went wrong because you counted steps, go back to the three rows of pictures in Part 2. If Q2 went wrong, compare the red and the gray line once more.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# ☆ Bonus
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## An explanation we haven't ruled out

You showed that the new word fails when a picture is already there. That can happen in two ways.

- **The model stops listening.** With a picture in the latent, the new word has little influence.
- **The new word pushes as hard as ever, and loses.** Red has a head start, blue adds its push at every step, and the sum still comes out red.

A count of winners can't tell these apart, because losing narrowly and losing clearly both count as "not blue". The orange bus from the play cell is a hint that at least sometimes the push is there.

Here is an experiment that could decide it. Take four runs per swap: start from the old word's latent or from the filler's, and go on with the new word or with the filler. Instead of a winner, use a continuous score, such as CLIP's margin or the mean colour of the thing's pixels.
The new word's push is its score minus the filler's score, once for each start. If the model stops listening, the push is smaller from the old start. If the pushes just add up, it's the same from both.
You have every function you need. Which result do you expect, and at which step would you look?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Predicting when a model commits to a class

A model that denoises from noise has to "commit" to one of the classes in its data at some point. Biroli et al.
(*Dynamical regimes of diffusion models*) predict when from the data alone: the noise has to be weak enough that the data's biggest direction of spread, the top eigenvalue of its covariance, isn't swamped.
With noise variance $\sigma^2 = (1-\bar\alpha)/\bar\alpha$ on the scale of the signal, classes become distinguishable when $\sigma^2$ falls to about $\lambda_{\max}$.
We write the prediction as a noise level, and check it against a classifier on noised data: the accuracy of a nearest-class-mean rule on noised samples should go from chance to perfect around that level.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the speciation noise level

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `speciation_noise_level(data)`: for `data` of shape [n, ...] return the top eigenvalue of its covariance (centre the data first and divide by `n`, not `n - 1`), flattening everything but the first dimension.

<details><summary>Hint</summary>

`t.linalg.eigvalsh` returns eigenvalues in ascending order.

</details>

<details><summary>Expected output</summary>

`All tests in `test_speciation_noise_level` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def speciation_noise_level(data: Tensor) -> Tensor:
#     """The top eigenvalue of the data's covariance: the noise variance at which its biggest direction of spread is swamped."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def speciation_noise_level(data: Tensor) -> Tensor:
    """The top eigenvalue of the data's covariance: the noise variance at which its biggest direction of spread is swamped."""
    flat = data.flatten(1).double()
    centred = flat - flat.mean(0)
    covariance = centred.T @ centred / len(flat)
    return t.linalg.eigvalsh(covariance)[-1]
# END SOLUTION
# HIDE
if MAIN:
    tests.test_speciation_noise_level(speciation_noise_level)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

images, _ = render_object_world(all_labels())
predicted = float(speciation_noise_level(images))
classes = all_labels()[:, 1]  # colour is the class
means = t.stack([images[classes == c].mean(0) for c in range(3)])
generator = t.Generator().manual_seed(0)
print(f"top eigenvalue of the 24 images' covariance: {predicted:.1f}")
for variance in (0.1, 1, 3, 10, 30, 100, 300, 1000):
    noisy = images + variance**0.5 * t.randn(24, *images.shape[1:], generator=generator)
    guess = ((noisy[:, None] - means[None]).flatten(2).square().sum(-1)).argmin(1)
    print(f"noise variance {variance:>6}: nearest-mean accuracy at identifying the colour {(guess == classes).float().mean():.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">top eigenvalue of the 24 images' covariance: 7.3
noise variance    0.1: nearest-mean accuracy at identifying the colour 1.00
noise variance      1: nearest-mean accuracy at identifying the colour 1.00
noise variance      3: nearest-mean accuracy at identifying the colour 0.96
noise variance     10: nearest-mean accuracy at identifying the colour 0.79
noise variance     30: nearest-mean accuracy at identifying the colour 0.71
noise variance    100: nearest-mean accuracy at identifying the colour 0.42
noise variance    300: nearest-mean accuracy at identifying the colour 0.50
noise variance   1000: nearest-mean accuracy at identifying the colour 0.38</pre>

</details>

The top covariance eigenvalue is 7.3. Colour accuracy on noised images is 0.96 at variance 3 and
0.79 at 10. Even at 30 it's 0.71, well above the chance level of one third. With only 24 samples per
noise level, this looks more like a gradual decline than a sharp threshold at 7.3.

At call 8 the *forward* schedule has noise variance $(1-\bar\alpha_8)/\bar\alpha_8 = 1.97$ on the scale
of the images. But `toy_pairs` starts sampling from pure Gaussian noise. Our classifier saw clean
images with noise added. Its accuracy can't tell us when the denoiser first uses the colour label.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **One model, one sampler.** Everything comes from Stable Diffusion 1.5 with 20 DDIM steps. Another model, or a sampler that adds fresh noise, can settle its words at other steps.
- **Eight scenes, one static each.** The intervals resample these eight. They say nothing about scenes of another kind, such as crowds or text.
- **A wiped latent is not a normal latent.** It has the right mean and spread, but at a late step the model expects a nearly finished picture. When the new word fails from late static, you can't tell "too few steps are left" from "the model has never seen this".
- **The reader picks one word.** An orange teapot, halfway between red and yellow, counts as "not yellow", just like a red one.
- **Enough isn't needed.** A held block that brings the old word back was enough to carry it. We never tested whether the word gets lost without it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further investigations

1. **Paint with time.** Tools for making pictures let you write a prompt that changes on the way, often called *prompt editing*. Use your curves to plan one: a picture with the layout of one prompt and the things of another. At which step do you switch?
2. **Another sampler.** Everything here rests on a sampler that adds no noise. Set `eta=1.0` in `scheduler.step` and give both runs the same extra noise. Is a colour still settled as early when fresh noise comes in at every step?
3. **A word that nobody gave.** Your filler runs also end up with *some* colour. Where does it come from? Take one static, use the filler prompt, and patch in the latents of other seeds at step 3.
4. **A toy that must remember.** Train the unplanted toy without the place in its label. Then the label no longer says everything, and the canvas is the only place where the thing's position can live. When is the place settled now?

## Reading

- [Activation patching in 1.4.1](../../../chapter1_transformer_interp/exercises/part41_indirect_object_identification/1.4.1_Indirect_Object_Identification_exercises.ipynb): clean and corrupt runs, and how calibration and controls work for transformers.
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (Song et al.): the sampler without fresh noise, which makes a saved state a complete description of the run.
- [Prompt-to-Prompt Image Editing with Cross Attention Control](https://arxiv.org/abs/2208.01626) (Hertz et al.): change a word and keep the picture, by patching attention maps for the first part of the run.
- [Localizing Object-level Shape Variations with Text-to-Image Diffusion Models](https://arxiv.org/abs/2303.11306) (Patashnik et al.): switches between prompts during denoising to vary the shape of one thing.
- [eDiff-I](https://arxiv.org/abs/2211.01324) (Balaji et al.): trains separate denoisers for early and late steps, because the text matters differently in each.
- [Dynamical regimes of diffusion models](https://www.nature.com/articles/s41467-024-54281-3) (Biroli et al.): speciation and collapse times from the data's covariance.
- [13.1](../part1_diffusion_cross_attention/13.1_Diffusion_Models_and_Cross-Attention_Attribution_exercises.ipynb) asks where in the picture a word acts, and [13.3](../part3_concept_directions_lora/13.3_Concept_Directions_and_Diffusion_LoRA_exercises.ipynb) moves a concept with a direction.
'''
