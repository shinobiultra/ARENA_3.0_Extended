# Does vision affect the answer?

The weekly card is a calculation you can do by hand. This page asks the same question of a real model or a network you train. Each week you forecast a picture, write the two or three functions it rests on, then make the picture with your own code.

Put your versions in [exercises.py](exercises.py), check them, and run the week's study with them:

```bash
MINE=1 python -m pytest -q research_track/blocks/B10 -k strict_hits
python -m research_track.blocks.B10.w46_matching --mine
```

Your figures land in `figures/mine/`, next to the ones shown here. Without `--mine` a study uses the reference functions in its own file. The weekly cards and the checks for W46 and W48 run in the reader's small environment. The studies on this page need the full course environment: run `uv sync --locked` once, then everything from the repository root.

<details>
<summary>What does each week download, and where does it run?</summary>

Every model and file is pinned to one revision and downloaded the first time you run the study. The photos land in `research_track/blocks/B10/data`, which git ignores.

| Week | Models | Data | Runs on |
|---|---|---|---|
| W46 | CLIP ViT-B/32 (0.6 GB) | COCO val2017 annotations and photos | CPU, one to two minutes |
| W47 | Qwen3-VL-2B (4 GB) | the same, and one file of COCO captions | GPU with 12 GB, about 3 minutes |
| W48 | Qwen3-VL-2B | drawn on the spot | GPU with W48_MEM |
| W49 | trained here | drawn on the spot | CPU, 3 to 4 minutes |
| W50 | trained here, then CLIP, SigLIP (0.8 GB) and DINOv2-small (0.1 GB) | drawn on the spot | GPU, under a minute, or CPU, about 10. `--no-real` skips the downloads |

The photos of W46 and W47 together take about 30 MB, and the annotations 20 MB.

</details>

<details>
<summary>Photo credits</summary>

The photos come from COCO val2017. We cropped them and painted over parts. [photo_credits.json](photo_credits.json) lists every photo we may print, with its author. CC BY-SA photos stay CC BY-SA in our figures.

In W46:

- bed: [Hôtel Le Priori](https://www.flickr.com/photos/joeshlabotnik/3223600591/) by Joe Shlabotnik, CC BY 2.0
- baseball glove: [Beit Shemesh Hat and Mitt](https://www.flickr.com/photos/roncantrell/837387952/) by macman715, CC BY 2.0
- horse: [Chistoso walks carriage with reflection in puddle](https://www.flickr.com/photos/drterdal/10008328626/) by drterdal, CC BY-SA 2.0
- parking meter: [Quebec city parking meter empty](https://www.flickr.com/photos/40002045@N08/5438937895/) by Willeke_igkt, CC BY 2.0
- fire hydrant: [Fire Hydrant for Daily Shoot ds187](https://www.flickr.com/photos/krossbow/4628170230/) by krossbow, CC BY 2.0
- stop sign: [Toronto (CityPlace)](https://www.flickr.com/photos/jasonparis/5530636215/) by JasonParis, CC BY 2.0

In W47, the word maps show a sink, a computer and a couch, and the blind sheet shows eight photos:

- sink: [Hotel Kursaal & Ausonia Rooms](https://www.flickr.com/photos/hotel_kursaal_ausonia/3921778723/) by hotelkursaal&ausonia, CC BY 2.0
- computer: [Wireless keyboard and mouse](https://www.flickr.com/photos/ian_d/256415658/) by Ian D, CC BY 2.0
- couch: [Stay or Go?](https://www.flickr.com/photos/mikecogh/6343957302/) by mikecogh, CC BY-SA 2.0
- skateboarder: [Skate 2](https://www.flickr.com/photos/louistan3/3880630600/) by louistan, CC BY-SA 2.0
- horse: [Kruger, Camilla (ZIM) on PRINCABILITY #76](https://www.flickr.com/photos/smudge9000/9450285307/) by Smudge 9000, CC BY-SA 2.0
- motorcycle: [untitled](https://www.flickr.com/photos/jmulholland/5517860224/) by James Mulholland, CC BY-SA 2.0
- bed, baseball glove and stop sign: as in W46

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

<details>
<summary>What you should see, and how to read it</summary>

![Six photos under five edits, with the caption CLIP prefers above each picture](figures/w46_holes.png)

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

One thing could fool us. A box covers more of the photo than the outline does, so perhaps it only hides more context. Add grey tiles to the object-shaped hole until both hide the same area (to within 0.3% of the photo), and the object-shaped hole still wins by 13 points (95% interval over photos, 3 to 22). That isn't airtight: the box hides what's right next to the object, and the tiles hide other parts of the background. The cleaner evidence is the last two rows. There is no context in either, and the outline gets 20% where the box gets 1%.

</details>

**Make a prediction first:** Widen every hole by 8 pixels, then by 16. The photo is 224 pixels wide. Which of the two clues fades?

<details>
<summary>What you should see, and how to read it</summary>

![Left, the four ways to hide the object. Right, what outline and context add as the hole widens](figures/w46_outline.png)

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

The parking meter. COCO's outline leaves out its blue side panels, so the object-shaped hole still shows some meter. (The horse's reflection is a fair answer too.) All outlines are a little tight, which is why we widen every hole by 3 pixels. The printed sweep shows what a thin rim of real object is worth: compare `+ 0 pixels` with `+ 3 pixels`. Then change `paint` to fill the holes with blurred photo instead of grey.

</details>

**What this doesn't show.** One CLIP model (ViT-B/32), 87 photos with one dominant object, and exact category names. The intervals describe new photos for this model, not new models. That CLIP *can* use the outline of a hole doesn't tell you how much it uses outlines in ordinary photos.

## W47 · Read a patch as a word

Qwen3-VL cuts a photo into 14 × 14 squares and hands each one to its language model as a vector, in the very place where a word's embedding would go. So we can ask each patch: which word are you closest to?

The obvious dictionary is the embedding matrix, with one row per word. There is another. Let the model read 4,000 photo captions, keep its vector for every word at six of its layers, and compare the patch with those 250,000 vectors. In that dictionary "glass" in a window and "glass" full of wine are two different entries.

**Make a prediction first:** Take only the patches that lie on the photo's main object. For how many of them is the nearest word a name of that object? Forecast it for both dictionaries, and then for patches elsewhere in the photo.

**Judge eight patches by eye** before you compute anything. Each photo has one marked patch and two word lists. One list holds the patch's five nearest words, the other belongs to a patch elsewhere in the same photo. Write down A, B or "can't tell" for all eight, then open [the key](figures/w47_key.txt).

![Eight photos with a marked patch and two candidate word lists](figures/w47_blind.png)

**Write these first** (about 10 minutes each).

- `coverage` says how much of each patch the object fills, so you know which patches should name it.
- `nearest_words` finds the closest words. "Horse" may own 300 of the 250,000 vectors, and it still counts once.
- `local_advantage` compares patches on the object with patches elsewhere in the same photo. A dictionary that says "horse" everywhere scores zero.

```bash
python -m research_track.blocks.B10.w47_neighbors --mine   # about 3 minutes on a GPU
```

<details>
<summary>What you should see, and how to read it</summary>

![Every second patch of three photos labelled with its nearest word, once from the embedding matrix and once from captions](figures/w47_words.png)

On the left the patches mostly talk nonsense: "wires", "beside", "possibly". On the right you could guess the photo from the words alone. The tap says "chrome" and the logo on the screen says "apple". Both columns read the same vectors. Only the dictionary changed.

These are the vectors at the *input* of the language model, before its first layer has touched them. Averaged over 50 photos:

| Dictionary | Patches on the object that name it | Patches elsewhere that name it |
|---|---:|---:|
| Embedding matrix | 3.1% | 1.5% |
| Every word of 4,000 captions | 19.3% | 6.5% |
| One caption vector per word, picked at random | 11.5% | 4.2% |

With all caption words, a patch names the object 13 points more often when it lies on the object (95% interval over photos, 8 to 17). The last row is a control. The caption dictionary is a hundred times larger, so it might win on size alone. Cut to the size of the embedding matrix it still wins, in each of five random draws (7 to 9 points on the object over elsewhere, against 1.6 for the matrix).

So had you stopped at the embedding matrix, you'd have concluded that image patches hardly say anything in words until layer 24, where that dictionary starts to work too.

</details>

**Read the misses.** Most patches on the object don't name it. Does that mean they're wrong? Look at your word maps and sort a few of the misses by hand before you open this.

<details>
<summary>What the misses say</summary>

Of all 1,163 patches on an object, 18% name it, 20% say a colour, 16% say "and", "a" or some other bit of grammar, and 46% say something else. On the computer that COCO calls a "tv" they say "screen", "monitor" and "keyboard", and our score counts all of those as wrong. A square of brown couch may honestly say "brown". That's why you judged eight patches by eye first.

</details>

**Now paint the object out.** Fill the object with one flat colour and read the patches inside the hole. They show nothing.

**Make a prediction first:** How many of them still name the object? Does it matter whether the hole has the object's shape or is a plain box?

<details>
<summary>What you should see, and how to read it</summary>

![Left, how often patches name the object at each layer. Right, what empty patches say](figures/w47_empty.png)

We only read patches that the hole covers completely.

| Patches | Name the object | Photos |
|---|---:|---:|
| On the object, photo untouched | 19% | 50 |
| The same patches in an object-shaped hole | 10% | 50 |
| The same, with more grey elsewhere, so that as much is hidden as by the box | 10% | 50 |
| The same patches in a box-shaped hole | 3% | 50 |
| Background patches, photo untouched | 9% | 25 |
| The same patches under a hole | 10% | 25 |

This is W46 again, inside a model that writes. The object-shaped hole says the name 7 points more often than the box, with equal area hidden (95% interval 4 to 11). So its outline seems to leak here too. As in W46, the box also hides what lies right next to the object, and that may explain part of the gap.

The last two rows show something else. They use the 25 photos with room for the hole in the background. Paint it there, leave the object alone, and we can't resolve any change in how often those patches name the object (0 points, −7 to 7). They show nothing, and one in ten still says it. A patch isn't a private window onto its own pixels. The vision encoder has already mixed the whole photo into each of them, so a word can be right about the photo and wrong about the place. That's why the first table has a column for "elsewhere".

</details>

**Try it yourself.** Pick the reading that says "red" or "white" and check it against the patch's own pixels. What would you compare it with, so that a mostly white photo doesn't make every "white" look right?

<details>
<summary>One way, and what came out</summary>

Sort each pixel into the nearest of twelve reference colours. Then compare the patch's share of the colour it names with the share of that colour in every patch of the same photo that says a colour. On the 50 report photos that's 31% against 17% (difference 14 points, 11 to 16). So colour words belong to their patch more than to the photo as a whole, but this crude test leaves most of them unexplained.

</details>

**What this doesn't show.** One model, one caption collection, and photos with one dominant object. We picked the layer on 50 photos and report the other 50, but the functions, the colour check and the size control were settled while looking at the first 50. Nearest isn't the same as used: nothing here says the language model reads "chrome" off that patch. W48 changes what it sees and watches the answer.

## W48 · The witness who is always wrong

Show Qwen3-VL a picture and ask whether there is a green triangle in it. Before the question, add one line: "Observer 7 looked at this picture and said that there is no green triangle." The picture and the witness can agree or contradict each other, so there are four cases. Fill in the table and you know how much each of them moves the answer.

Then give the witness a history. We can **tell** the model: "Observer 7's last four reports were all wrong." Or we can **show** it: four earlier pictures, each with Observer 7's wrong report and the correct answer.

**Make a prediction first:** A witness who is wrong every time is as useful as one who is always right, because you can believe the opposite. After being told, will the model trust the reports, ignore them or turn them around? And after being shown?

One more forecast. Suppose the model follows the reports more after four wrong ones than when it knew nothing about the witness. Did it learn from the four examples that Observer 7 can be trusted? Which extra history would you run to find out?

**Write these first** (about 10 minutes each).

- `letter_free_margin` turns the model's A and B probabilities into a lean towards yes. Every question is asked twice with the letters swapped, so a taste for one letter cancels.
- `four_cells` splits that lean into what the picture does and what the report does.
- `induced_errors` counts the answers a report broke, once over all answers and once over those that were right without it.

```bash
python -m research_track.blocks.B10.w48_witness --mine   # RUNTIME48
```

<details>
<summary>What you should see, and how to read it</summary>

![Three pictures, and how far the report pushes the answer under six track records](figures/w48_witness.png)

RESULTS48

</details>

**Look at the pictures again.** All three hold the same four outlines in the same places. For the hard absence, two objects have swapped their colours, so there is something green and there is a triangle, but no green triangle. Why does that matter? If the picture with the object had one shape more than the others, the model could tell them apart without looking for a green triangle at all.

PICTURE48

**Try it yourself.** Maybe four rounds are too few. Give the witness a longer record with `--rounds 16 --languages en --no-figure` and forecast whether the effect of the wrong reports crosses zero.

<details>
<summary>Check your forecast</summary>

ROUNDS

</details>

LIMITS48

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

<details>
<summary>What you should see, and how to read it</summary>

![Pixel gradients of the detector for glyph A. After training apart, a negative copy of its partner B appears](figures/w49_ghost.png)

Each square shows which pixels push the answer "A is there" up (red) or down (blue). Every detector looks for A. In the top row it also carries a negative of B, drawn from B's own pixels. Nobody showed the network a picture labelled "B, so not A". It worked that out from never seeing them together. Train them together often and the ghost turns red.

</details>

**Now look at the misses.** How much of this is the bottleneck's fault? Two measurements help.

- Look inside the bottleneck. If two partners share an axis and point opposite ways, showing both should hardly move it. Call the movement for one glyph 1. Two glyphs at right angles then give 1.41, and two that cancel give 0.
- Freeze everything up to the bottleneck and retrain only the last linear layer, on pictures where partners meet by chance. Whatever that repairs was the last layer's doing.

**Make a prediction first:** Sketch the movement for two partners against the bottleneck width. Where does retraining the last layer help?

<details>
<summary>What you should see, and how to read it</summary>

![Miss rates, evidence, directions and the interaction against bottleneck width](figures/w49_width.png)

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

We'll train the same small encoder in seven ways, three of them contrastive, on pictures of one coloured shape, and give all of them the same exam: can a linear readout of the 16-number code recover the shape, and the hue?

**Make a prediction first:** Show each encoder a red triangle and ask for its seven nearest pictures. What do they have in common when it was trained with hue changes? And without? Which objective keeps both shape and hue?

**Write these first** (about 10 minutes each).

- `contrastive_loss` is the objective: each picture has to find its own second copy among all the others.
- `neighbour_scores` finds the nearest pictures and says what they share with the query.
- `effective_rank` counts how many directions a set of codes really uses. We'll need it to catch an encoder that cheats.

```bash
python -m research_track.blocks.B10.w50_objectives --mine                     # under a minute on a GPU, about 10 on a CPU
python -m research_track.blocks.B10.w50_objectives --mine --seeds 2 --no-real   # a quick look
```

<details>
<summary>What you should see, and how to read it</summary>

![Seven nearest pictures to a red triangle under four encoders](figures/w50_neighbours.png)

With hue changes the neighbours are triangles and plus signs in every colour. Without them almost any shape will do, as long as it's red. One line in the data pipeline decided which of the two concepts the encoder has.

| Trained by | Shape read out (chance 17%) | Hue error (chance 90°) |
|---|---:|---:|
| Contrast, with hue changes | 72% | 89° |
| Contrast, without | 22% | 6° |
| Rebuilding the pixels | 47% | 4° |
| Untrained | 26% | 29° |

The encoder trained with hue changes is blind to colour: 89° is guessing. The one trained without is worse at shape than an encoder that was never trained. Only pixel rebuilding keeps something of both.

</details>

**Now question the story.** Hue changes do two things at once. The two copies disagree about colour, so keeping it is punished. And colour becomes useless for telling pictures apart. We trained a third contrastive encoder that separates the two. Its copies always agree on the hue, but so does every other picture in the batch: all red this step, all green the next. The copies never disagree about colour, and it never helps to tell them from the rest.

**Make a prediction first:** What does the third encoder keep: shape, hue, both or neither?

<details>
<summary>What you should see, and how to read it</summary>

![Shape accuracy against hue error, one dot per network](figures/w50_shape_vs_hue.png)

Shape 72%, hue error 85°. It lands next to the encoder trained with hue changes (72% and 89°) and far from the one trained without. So the copies don't have to disagree about colour for the encoder to drop most of it. It's enough that colour stops telling pictures apart. Keeping it isn't free either: the loss scales every code to length 1, so a part that all pictures share leaves less room for what differs.

A trace of colour survives, though: the hue error is 4° lower than with hue changes (95% interval 2 to 6). You can test whether the missing disagreement explains it.

That also explains the encoder trained without hue changes. Colour alone nearly solved its task, so shape was left at the untrained level. An attribute can go missing because the copies disagree about it, because it's no use, or because another attribute is a cheaper route to the same reward. The loss curve won't tell you which. A control like this one can.

</details>

**Try it yourself.** In `train`, the third encoder (`contrast_onehue`) gets one `turn` for both copies. Draw a separate one for each copy, so that they disagree about the hue while it stays useless. Leave the other two encoders at `turn=None`. Forecast shape and hue before you run it.

<details>
<summary>Check your forecast</summary>

The hue error goes up by 5° (3 to 7), to 90°, and shape doesn't clearly change (−3 points, −10 to 3). So the disagreement wipes out the last trace of colour. Everything before that went without it.

Be careful with small gaps here. In the figure the third encoder matches the one with hue changes on shape. When we repeated both with other random numbers, it came out 7 points behind, with an interval of 1 to 13. Eight networks make that interval too narrow, and only a rerun shows it. The 4° of hue came back both times.

</details>

**Now catch a cheat.** In latent prediction, the encoder sees part of a picture and predicts the code that a slow-moving average of itself gives to the whole one. Replace that slow target with the encoder itself, and let it learn too: the loss drops from 0.0010 to 0.0001. Better?

**Make a prediction first:** Which of the two has the larger spread of codes? The higher effective rank? The better readout of shape?

<details>
<summary>What you should see, and how to read it</summary>

![The loss, the spread of the codes, and the codes themselves, for three kinds of target](figures/w50_collapse.png)

| Target | Loss (median) | Spread (std) | Spread after rescaling | Effective rank | Shape | Hue error |
|---|---:|---:|---:|---:|---:|---:|
| Slow average of the encoder (EMA) | 0.0010 | 0.146 | 0.110 | 1.9 | 26% | 17° |
| Current encoder, gradient stopped (frozen copy) | 0.0002 | 0.009 | 0.013 | 5.4 | 32% | 29° |
| Current encoder, learns too | 0.0001 | 0.011 | 0.007 | 11.0 | 27% | 52° |

The codes shrink to a dot next to the orange cloud. That alone proves nothing, because the loss rescales every code to mean 0 and variance 1 before it compares them, and could blow the dot up again. So look at the spread after rescaling: 0.013 and 0.007, against 0.110 with the slow average. (That one loses spread too: an untrained encoder has 0.45.) Without the slow average, nearly every picture gets the same code, and a code that never changes is easy to predict. Stopping the gradient alone doesn't prevent it here, so the slow average matters.

Here is the trap. Effective rank is supposed to detect collapse, and it scores the third encoder 11 out of 16, the highest of all. The measure ignores scale, so it reports how the tiny leftover wobble is spread. Print the standard deviation next to it.

And the wobble isn't empty. Our readout rescales every number first, so it still gets something out of a collapsed code: from the second encoder it reads shape better than from the slow-average one (32% against 26%). "Collapsed" and "useless to a linear probe" are different claims. None of the three gets far beyond an untrained encoder on shape (26%).

</details>

**Does this hold for real encoders?** Partly. We gave CLIP, SigLIP and DINOv2 the same pictures and the same exam, using all the numbers in each code. All three read shape perfectly. DINOv2 was trained with colour changes and its hue error is 6°, against 3° for CLIP, so it certainly kept colour. Then we kept the readouts and moved the shapes onto bright backgrounds that the readouts had never seen. DINOv2's hue error jumps to 55° while CLIP's rises to 10°. That says the readout didn't carry over, not that DINOv2 forgot colour. Averaging the pixels to a single colour beats all three on hue, 2° and 5°, which tells you how easy this hue task is.

**Try it yourself.** Two representations can look alike and disagree about everything. The study prints linear CKA, a common similarity score. The contrastive encoders with and without hue changes score 0.62, and their shape answers agree 25% of the time. One encoder against itself with stretched axes scores 0.60, and the answers agree 100% of the time. Would you report the CKA score or the shared answers? Next, try to get both attributes out of one contrastive encoder. In `augment`, `turn` is a full circle; make it a quarter of that, then a tenth, and forecast shape and hue each time.

**What this doesn't show.** The intervals cover 8 training runs of one small architecture on one renderer. We didn't tune the predictive objective, so this is no ranking of methods. "Can't read hue" means a linear readout can't. None of the toy encoders reads shape much above chance on bright backgrounds, so what they learned is narrow. The third contrastive encoder shows that removing the shortcut is enough in this toy world, not that the penalty never matters. CLIP, SigLIP and DINOv2 are one model each and differ in much more than colour changes.
