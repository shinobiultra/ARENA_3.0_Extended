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

The control costs nothing, so a hole as such isn't the problem. Hiding the object costs a lot, yet more than a third of the photos keep their caption with no object pixel left.

Two clues do that work. The context alone (the box) gives 22% and the outline alone (the black shape) gives 20%. The hole that hides the object also draws it.

One thing could fool us. A box covers more of the photo than the outline does, so perhaps it only hides more context. Add grey tiles to the object-shaped hole until both hide the same area, and the outline is still worth 13 points (95% interval over photos, 3 to 22).

</details>

**Make a prediction first:** Widen every hole by 8 pixels, then by 16. The photo is 224 pixels wide. Which of the two clues fades?

![Left, the four ways to hide the object. Right, what outline and context add as the hole widens](figures/w46_outline.png)

<details>
<summary>Help - how should I interpret this?</summary>

The outline is worth 20 points with a tight hole and 6 points once the hole is 16 pixels wider. The context stays near 20 throughout. Widening the hole rounds off the shape and barely touches the context, so the clue that fades is the shape.

So "I masked the object" is a claim to check. The mask can carry the object's name into the picture. A box, a blurred edge or a black shape on white tells you how much.

</details>

**Now read the columns.** The study also lets each caption choose its picture: the edited one against every intact photo that lacks the object. A black *box* on white wins 26% of the time, although it shows nothing at all. As a row, the same box gets 1%.

<details>
<summary>Why do the two directions disagree?</summary>

A row compares captions for one picture, so anything that lifts all of that picture's scores cancels. A column compares pictures. A plain black shape scores fairly high with many captions, and that lift doesn't cancel. The bare outline gets 59% by column and 20% by row for the same reason.

If you had only checked retrieval by caption, you'd have concluded that a silhouette is nearly as good as the photo (62%). Report both directions, and add a picture that contains nothing.

</details>

**Try it yourself.** One column of the figure cheats: some of the real object is still visible in its object-shaped hole. Find it before you open the answer.

<details>
<summary>Which one?</summary>

The parking meter. COCO's outline leaves out its blue side panels, so both "holes" there still show some meter. All outlines are a little tight, which is why we widen every hole by 3 pixels. Run `--grow 0` to see how much a thin rim of real object is worth, then change `paint` to fill the holes with blurred photo instead of grey.

</details>

**What this doesn't show.** One CLIP model (ViT-B/32), 87 photos with one dominant object, and exact category names. The intervals describe new photos for this model, not new models. That CLIP *can* use the outline of a hole doesn't tell you how much it uses outlines in ordinary photos.
