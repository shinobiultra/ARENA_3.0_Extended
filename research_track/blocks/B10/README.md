# Does vision affect the answer?

The weekly card is a calculation you can do by hand. This page asks the same question of a real model or a network you train. Each week you forecast a picture, write the two or three functions it rests on, then make the picture with your own code.

Put your versions in [exercises.py](exercises.py), check them, and run the week's study with them:

```bash
MINE=1 python -m pytest -q research_track/blocks/B10/test_studies.py -k strict_hits
python -m research_track.blocks.B10.w46_matching --mine
```

Without `--mine` a study uses the reference functions in its own file. Run everything from the repository root in the [study environment](../../../docs/mastery/install_study.md).

<details>
<summary>Photo credits</summary>

The photos come from COCO val2017. We cropped them and painted over parts. [photo_credits.json](photo_credits.json) lists every photo we may print, with its author. In the W46 figure:

- bed: [Hôtel Le Priori](https://www.flickr.com/photos/joeshlabotnik/3223600591/) by Joe Shlabotnik, CC BY 2.0
- baseball glove: [Beit Shemesh Hat and Mitt](https://www.flickr.com/photos/roncantrell/837387952/) by macman715, CC BY 2.0
- horse: [Chistoso walks carriage with reflection in puddle](https://www.flickr.com/photos/drterdal/10008328626/) by drterdal, CC BY-SA 2.0 (so are our edits of it)
- parking meter: [Quebec city parking meter empty](https://www.flickr.com/photos/40002045@N08/5438937895/) by Willeke_igkt, CC BY 2.0
- fire hydrant: [Fire Hydrant for Daily Shoot ds187](https://www.flickr.com/photos/krossbow/4628170230/) by krossbow, CC BY 2.0
- stop sign: [Toronto (CityPlace)](https://www.flickr.com/photos/jasonparis/5530636215/) by JasonParis, CC BY 2.0

</details>

## W46 · Hide the object, keep its outline

Take a photo of a horse pulling a cart and paint over every horse pixel. Then ask CLIP which of 80 captions, from "a photo of an airplane" to "a photo of a zebra", fits best. If it still says horse, what did it use?

We'll do this to 87 photos from COCO, each with one clear main object, and score a photo as right when it prefers the main object's caption to the caption of every object that isn't in the photo. Four edits hide or keep different things:

| Edit | Object's pixels | Object's outline | The rest of the photo |
|---|---|---|---|
| Same hole elsewhere | visible | visible | partly hidden |
| Object-shaped hole | hidden | **visible** | visible |
| Box-shaped hole | hidden | hidden | visible |
| Black shape on white | hidden | **visible** | hidden |

**Make a prediction first:** CLIP is right on 76% of the untouched photos. How many does it get with the object-shaped hole, and how many with the box? Would you have used the object-shaped hole to remove an object?

**Write these first** (about 10 minutes each).

- `strict_hits` scores a similarity matrix by rows, with ties as misses. Called on the transpose, it scores columns.
- `move_mask` builds the control. The same hole has to go somewhere that covers no object, without part of it sliding off the photo.
- `two_by_two` separates what the outline adds from what the context adds, photo by photo.

```bash
python -m research_track.blocks.B10.w46_matching --mine   # one to two minutes on CPU
```

![Six photos under five edits, with the caption CLIP prefers above each picture](figures/w46_holes.png)

<details>
<summary>Help - how should I interpret this?</summary>

Read down the horse column. CLIP calls the horse-shaped hole a cow, the box a truck, and the bare black shape a horse. (Look at the puddle too: the horse's reflection isn't part of COCO's outline, so it stays.) Over all 87 photos:

| Picture | Right caption |
|---|---:|
| Photo | 76% |
| Same hole elsewhere | 79% |
| Object-shaped hole | 37% |
| Box-shaped hole | 22% |
| Black shape on white | 20% |
| Black box on white | 1% |

The control costs nothing, so a hole as such isn't the problem. Hiding the object costs a lot, yet more than a third of the photos keep their caption with the object painted over.

Two clues do that work. The context alone (the box) gives 22% and the outline alone (the black shape) gives 20%. The hole that hides the object also draws it.

One thing could fool us. A box covers more of the photo than the outline does, so perhaps it only hides more context. Add grey tiles to the object-shaped hole until both hide the same area, and the object-shaped hole still wins by 13 points (95% interval over photos, 3 to 22). That isn't airtight: the box hides what's right next to the object, and the tiles hide other parts of the background. The cleaner evidence is the last two rows. There is no context in either, and the outline gets 20% where the box gets 1%.

</details>

**Make a prediction first:** Widen every hole by 8 pixels, then by 16. The photo is 224 pixels wide. Which of the two clues fades?

![Left, the four ways to hide the object. Right, what outline and context add as the hole widens](figures/w46_outline.png)

<details>
<summary>Help - how should I interpret this?</summary>

The outline is worth 20 points with a tight hole and 6 points once the hole is 16 pixels wider. The context stays near 20 throughout. Widening the hole rounds off the shape and barely touches the context, so the clue that fades is the shape.

So "I masked the object" is a claim to check. The mask can carry the object's name into the picture. A box, a blurred edge or a black shape on white tells you how much.

</details>

**Now read the columns.** Turn the question around and let each caption choose its picture: the edited one against every intact photo that lacks the object.

**Make a prediction first:** The picture is a plain black box on white. As a row it gets the right caption 1% of the time. How often does the right caption pick this box over all the real photos?

<details>
<summary>How often, and why?</summary>

It wins 26% of the time, although it shows nothing at all.

A row compares captions for one picture, so anything that lifts all of that picture's scores cancels. A column compares pictures. If a plain black shape scores fairly high with many captions, that lift doesn't cancel. The bare outline gets 59% by column and 20% by row.

If you had only checked retrieval by caption, you'd have concluded that a silhouette is nearly as good as the photo (62%). Report both directions, and add a picture that contains nothing.

</details>

**Try it yourself.** One column of the figure cheats: some of the real object is still visible in its object-shaped hole. Find it before you open the answer.

<details>
<summary>Which one?</summary>

The parking meter. COCO's outline leaves out its blue side panels, so both "holes" there still show some meter. All outlines are a little tight, which is why we widen every hole by 3 pixels. Run `--grow 0` to see how much a thin rim of real object is worth, then change `paint` to fill the holes with blurred photo instead of grey.

</details>

**What this doesn't show.** One CLIP model (ViT-B/32), 87 photos with one dominant object, and exact category names. The intervals describe new photos for this model, not new models. That CLIP *can* use the outline of a hole doesn't tell you how much it uses outlines in ordinary photos.

## W49 · Two glyphs that never met

Draw eight little glyphs, give each its own place in a noisy picture, and train a small network to say which ones are there. Now split the glyphs into four pairs, and make sure the two partners of a pair are never in the same training picture. After training, show a picture with both.

One story says they collide. The network squeezes the picture through a narrow bottleneck, and two features that never meet can safely share a direction there. Another says nothing collides: the network simply learned that seeing B is evidence against A. The two stories predict different things when we widen the bottleneck, so we'll vary the width and the pairing separately. Every glyph appears in 30% of the training pictures throughout.

**Make a prediction first:** With eight glyphs and 16 numbers in the bottleneck, every glyph can have its own direction. How often does the network miss at least one of the two partners? How often with 4 numbers? And how often for two glyphs from different pairs, which did meet in training?

**Write these first** (about 10 minutes each).

- `pair_presence` draws which glyphs appear. It sets how often partners meet without changing how often each one appears.
- `added_evidence` adds the partner's pixels to a picture of A and measures what happens to "A is there". Any extra ink might do that, so it subtracts what a stranger's pixels do.
- `interaction` compares partners with strangers, and that difference with the one under chance pairing.

```bash
python -m research_track.blocks.B10.w49_overlap --mine   # about 4 minutes on CPU for 216 networks
```

![Pixel gradients of the detector for glyph A. After training apart, a negative copy of its partner B appears](figures/w49_ghost.png)

<details>
<summary>Help - how should I interpret this?</summary>

Each square shows which pixels push the answer "A is there" up (red) or down (blue). Every detector looks for A. In the top row it also carries a negative of B, drawn from B's own pixels. Nobody showed the network a picture labelled "B, so not A". It worked that out from never seeing them together. Train them together often and the ghost turns red.

</details>

**Now look at the misses.** How much of this is the bottleneck's fault? Two measurements help.

- Look inside the bottleneck. If two partners share an axis and point opposite ways, showing both should hardly move it. Call the movement for one glyph 1. Two glyphs at right angles then give 1.41, and two that cancel give 0.
- Freeze everything up to the bottleneck and retrain only the last linear layer, on pictures where partners meet by chance. Whatever that repairs was the last layer's doing.

**Make a prediction first:** Sketch the movement for two partners against the bottleneck width. Where does retraining the last layer help?

![Miss rates, evidence, directions and the interaction against bottleneck width](figures/w49_width.png)

<details>
<summary>Help - how should I interpret this?</summary>

Networks trained with partners apart, pictures with two glyphs:

| Bottleneck | Movement, two strangers | Movement, two partners | Partners: one or both missed | Same, last layer retrained |
|---:|---:|---:|---:|---:|
| 4 | 1.38 | 0.37 | 100% | 100% |
| 6 | 1.30 | 0.51 | 94% | 78% |
| 8 | 1.39 | 1.05 | 55% | 11% |
| 16 | 1.39 | 1.09 | 54% | 9% |

Two strangers are missed about 3% of the time at all four widths.

With 4 numbers the first story fits. Eight glyphs share four axes, and the two partners sit on one axis pointing opposite ways (cosine −0.99). Show both and most of the movement disappears. Retraining the last layer doesn't help, because along that axis "both" looks much like "neither". The bottleneck isn't empty, though: ask only *which* of the four pairs is there, and the nearest average answers correctly 70% of the time, where chance is 25%.

With 8 or 16 numbers the second story explains most of it. There's room for everyone and all networks are 98 to 99% accurate on ordinary pictures, yet half of the partner pictures still go wrong. Retraining the last layer repairs most of that, so both glyphs were in there and the last layer had learned not to believe it. The ghost is faint at this width, but adding B's pixels still costs A 6.6 logits more than adding a stranger's (95% interval 6.4 to 6.7).

Is that even an error? An ideal observer who trusts the training pictures would never report both partners, so it would miss one every single time. The wide networks do better than that.

A template match on the raw pixels misses 0.3%, so the pictures themselves aren't ambiguous.

</details>

**Try it yourself.** How many pictures of A and B together does it take to lift the ghost? Set the probability for "never" to 0.01 in `CONDITIONS` and forecast the miss rate at widths 4 and 16. Each network sees 2,000 batches of 128 pictures, so 1% means about 2,600 pictures of A with B.

<details>
<summary>Check your forecast</summary>

| Partners together in | Missed at width 4 | Missed at width 16 |
|---:|---:|---:|
| 0% of pictures | 100% | 54% |
| 0.3% | 100% | 29% |
| 1% | 100% | 16% |
| 3% | 100% | 8% |

A few meetings teach the wide network a lot and the narrow one nothing. (Six worlds for the last three rows.)

</details>

**What this doesn't show.** The intervals cover 12 independently drawn worlds of one small architecture. Clean accuracy matches across training conditions only at widths 8 and 16, so read the narrow end as "geometry can do this", not as a measured price. At widths 8 and 16, retraining still leaves 6 to 7 points of the interaction, and the partners still move the bottleneck less than strangers do, so geometry plays some part there too. The miss rate ignores false alarms. Accuracy on ordinary pictures would show those, and after retraining it is 98% at widths 8 and 16. Nothing here says which story fits CLIP.

## W50 · Teach it what to ignore

A contrastive encoder gets two altered copies of a picture and learns to give them the same code, one that no other picture in the batch has. Suppose the alterations include random hue changes. The encoder is now rewarded for treating a red triangle and a green one as the same thing. That's the usual story for why such encoders lose colour. This week tests the story.

We'll train the same small encoder in seven ways, on pictures of one coloured shape, and give all of them the same exam: can a linear readout of the 16-number code recover the shape, and the hue?

**Make a prediction first:** Show each encoder a red triangle and ask for its seven nearest pictures. What do they have in common when it was trained with hue changes? And without? Which objective keeps both shape and hue?

**Write these first** (about 10 minutes each).

- `contrastive_loss` is the objective: each picture has to find its own second copy among all the others.
- `neighbour_scores` finds the nearest pictures and says what they share with the query.
- `effective_rank` counts how many directions a set of codes really uses. We'll need it to catch an encoder that cheats.

```bash
python -m research_track.blocks.B10.w50_objectives --mine                     # about 20 minutes on a busy CPU
python -m research_track.blocks.B10.w50_objectives --mine --seeds 2 --no-real   # a quick look
```

![Seven nearest pictures to a red triangle under eight encoders](figures/w50_neighbours.png)

<details>
<summary>Help - how should I interpret this?</summary>

With hue changes the neighbours are triangles and plus signs in every colour. Without them they're circles, bars and rings, all red. One line in the data pipeline decided which of the two concepts the encoder has.

| Trained by | Shape read out (chance 17%) | Hue error (chance 90°) |
|---|---:|---:|
| Contrast, with hue changes | 72% | 89° |
| Contrast, without | 22% | 6° |
| Rebuilding the pixels | 47% | 4° |
| Untrained | 26% | 29° |

The encoder trained with hue changes is blind to colour: 89° is guessing. The one trained without is worse at shape than an encoder that was never trained. Only pixel rebuilding keeps something of both.

</details>

**Now question the story.** Hue changes do two things at once. They punish the encoder for keeping colour, because the two copies disagree about it. They also make colour useless for telling pictures apart. The figure has a third contrastive encoder that separates the two. Its copies always agree on the hue, but so does every other picture in the batch: all red this step, all green the next. Nothing punishes it for keeping colour.

**Make a prediction first:** What does the third encoder keep: shape, hue, both or neither?

![Shape accuracy against hue error for every trained network](figures/w50_shape_vs_hue.png)

<details>
<summary>Help - how should I interpret this?</summary>

It lands almost on top of the encoder trained with hue changes: shape 72%, hue error 85°. So here the penalty hardly matters. Take away colour as a way to tell pictures apart and the encoder turns to shape, and it lets colour go although nothing asked it to.

That also explains the encoder trained without hue changes. Colour alone nearly solved its task, so shape was left at the untrained level. An attribute can go missing because the objective punishes it, because it's no use, or because another attribute is a cheaper route to the same reward. The loss curve won't tell you which. A control like this one can.

</details>

**Now catch a cheat.** In latent prediction, the encoder sees part of a picture and predicts the code that a slow-moving average of itself gives to the whole one. Replace that slow target with the encoder itself, and let it learn too: the loss drops from 0.0021 to 0.0001. Better?

**Make a prediction first:** Which of the two has the larger spread of codes? The higher effective rank? The better readout of shape?

![The loss, the spread of the codes, and the codes themselves, for three kinds of target](figures/w50_collapse.png)

<details>
<summary>Help - how should I interpret this?</summary>

| Target | Loss | Spread (std) | Effective rank | Shape | Hue error |
|---|---:|---:|---:|---:|---:|
| Slow average of the encoder | 0.0021 | 0.146 | 1.9 | 26% | 17° |
| Current encoder, gradient stopped | 0.0017 | 0.009 | 5.4 | 32% | 29° |
| Current encoder, learns too | 0.0001 | 0.011 | 11.0 | 27% | 52° |

Without the slow average, nearly every picture gets the same code, which makes prediction easy. The codes shrink to a dot next to the orange cloud. Stopping the gradient alone doesn't prevent it here, so the slow average matters.

Here is the trap. Effective rank is supposed to detect collapse, and it scores the third encoder 11 out of 16, the highest of all. The measure ignores scale, so it reports how the tiny leftover wobble is spread. Print the standard deviation next to it.

And the wobble isn't empty. Our readout rescales every number first, so it still gets something out of a collapsed code: the second encoder reads shape a little better than the slow-average one. "Collapsed" and "useless to a linear probe" are different claims. None of the three does much better than an untrained encoder on shape (26%).

</details>

**Does this hold for real encoders?** Partly. We gave CLIP, SigLIP and DINOv2 the same pictures and the same exam, using all the numbers in each code. All three read shape perfectly. DINOv2 was trained with colour changes and its hue error is 6°, against 3° for CLIP, so it certainly kept colour. Then we kept the readouts and moved the shapes onto bright backgrounds that the readouts had never seen. DINOv2's hue error jumps to 55° while CLIP's stays at 10°. That says the readout didn't carry over, not that DINOv2 forgot colour. Averaging the pixels to a single colour beats all three on hue, 2° and 5°, which tells you how easy this hue task is.

**Try it yourself.** Two representations can look alike and disagree about everything. The study prints linear CKA, a common similarity score. The two contrastive encoders score 0.62, and their shape answers agree 25% of the time. One encoder against itself with stretched axes scores 0.60, and the answers agree 100% of the time. Which of the two numbers would you put in a paper? Then try to get both attributes out of one contrastive encoder. In `augment`, `turn` is a full circle; make it a quarter of that, then a tenth, and forecast shape and hue each time.

**What this doesn't show.** The intervals cover 8 training runs of one small architecture on one renderer. We didn't tune the predictive objective, so this is no ranking of methods. "Can't read hue" means a linear readout can't. None of the toy encoders reads shape much above chance on bright backgrounds, so what they learned is narrow. The third contrastive encoder shows that removing the shortcut is enough in this toy world, not that the penalty never matters. CLIP, SigLIP and DINOv2 are one model each and differ in much more than colour changes.
