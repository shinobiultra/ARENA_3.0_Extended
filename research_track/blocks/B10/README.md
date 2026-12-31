# Does vision affect the answer?

Start with the [Visual Evidence exercises](Visual-Evidence_exercises.ipynb) or the
[worked notebook](Visual-Evidence_solutions.ipynb). Run the setup cell from inside your ARENA
checkout with the full course environment. The pair works offline on CPU with saved Qwen examples
and short training runs. The five longer studies below use separate scripts.

Each week's card in the reader has a calculation you can do by hand. This page asks the same question of a real model or a network you train. Each week you forecast a picture, write the few functions it rests on, then make the picture with your own code.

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
| W47 | Qwen3-VL-2B (4 GB) | the same, and one file of COCO captions | GPU with 12 GB, 3 to 5 minutes |
| W48 | Qwen3-VL-2B | drawn on the spot | GPU with 8 GB, up to 20 minutes |
| W49 | trained here | drawn on the spot | CPU, 4 minutes or more |
| W50 | trained here, then CLIP, SigLIP (0.8 GB) and DINOv2-small (0.1 GB) | drawn on the spot | GPU, under a minute, or CPU, 10 minutes or more. Only `--real` downloads the three |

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

We'll do this to 87 photos from COCO, each with one clear main object, and score a photo as right when it prefers the main object's caption to the caption of every object that isn't in the photo. Five edits hide or keep different things. The first is the control:

| Edit | Object's pixels | Object's outline | The rest of the photo |
|---|---|---|---|
| Same hole elsewhere | visible | visible | partly hidden |
| Object-shaped hole | hidden | **visible** | visible |
| Box-shaped hole | hidden | hidden | visible |
| Outline only: a black shape on white | hidden | **visible** | hidden |
| Box only: a black box on white | hidden | hidden | hidden |

**Look at one photo first.** Cover the two pictures on the left, where the horse is still there. What would you call each of the other four, and what gives it away?

![One photo and its five edits](figures/w46_look.png)

Then ask CLIP. This prints its three best captions for each picture. Try other kinds too, such as "airplane" or "bus":

```bash
# 15 seconds on CPU
python -m research_track.blocks.B10.w46_matching --look horse
```

**Make three predictions first.** One run answers all of them, so write them down now.

1. CLIP is right on 76% of the untouched photos. How many does it get with the object-shaped hole, and how many with the box?
2. Now widen every hole by 8 pixels, then by 16. The photo is 224 pixels wide. Which clue fades, the outline or the context?
3. Now each caption chooses among pictures: the edited photo and every untouched photo that lacks the object. How often does the right caption prefer a plain black box to all the real photos?

**Write these first.**

- `hide_four_ways` (15 minutes) is the experiment itself. It turns a photo and a mask into the last four pictures of the table.
- `strict_hits` (10 minutes) scores a similarity matrix by rows, with ties as misses. Called on the transpose, it scores columns.
- `move_mask` (20 minutes) builds the control. The same hole has to go somewhere that covers no object, without part of it sliding off the photo.
- `two_by_two` (5 minutes) takes the last four rows of the table and separates what the outline adds from what the context adds, photo by photo.

<details>
<summary>Hints</summary>

- `hide_four_ways`: a brown horse pulls the mean colour of the whole photo towards brown. What would the hole then tell CLIP?
- `strict_hits`: what score should a caption get that isn't allowed to win, if similarities can be negative?
- `move_mask`: `np.roll` brings back at the top what leaves at the bottom. Try the positions in order of distance and stop at the first free one.
- `two_by_two`: subtracting two arrays of bools is an error in NumPy.

</details>

```bash
# one to two minutes on CPU
python -m research_track.blocks.B10.w46_matching --mine
```

<details>
<summary>What you should see, and how to read it</summary>

![Six photos, untouched and under four edits, with the caption CLIP prefers above each picture](figures/w46_holes.png)

Read down the horse column. CLIP calls the horse-shaped hole a cow, the box a truck, and the bare black shape a horse. Cow is wrong, but it's an animal. (Look at the puddle too: the horse's reflection isn't part of COCO's outline, so it stays.) Over all 87 photos:

| Picture | Right caption |
|---|---:|
| Photo | 76% |
| Same hole elsewhere | 79% |
| Object-shaped hole | 37% |
| Box-shaped hole | 22% |
| Outline only: a black shape on white | 20% |
| Box only: a black box on white | 1% |

The control costs nothing, so a hole as such isn't the problem. Hiding the object costs a lot, yet more than a third of the photos keep their caption with the object painted over.

Two clues do that work. The context alone (the box) gives 22% and the outline alone (the black shape) gives 20%. That 20% isn't spread evenly. CLIP names all 4 airplanes and 3 of 4 horses from the bare outline, but none of the 7 buses and 9 trains. The outline of a bus is nearly a box. The hole that hides the object also draws it. The outline helps about as much with the rest of the photo there (15 points) as without it (18): the interaction is −3 points, with an interval from −14 to 7.

One thing could fool us. A box covers more of the photo than the outline does, so perhaps it only hides more context. Add tiles of the same flat colour to the object-shaped hole, away from every object, until both hide exactly the same number of pixels. The object-shaped hole still wins by 14 points (95% interval over photos, 5 to 23). That isn't airtight: the box hides what's right next to the object, and the tiles hide other parts of the background. The cleaner evidence is the last two rows. There is no context in either, and the outline gets 20% where the box gets 1%.

</details>

**Back to your second prediction.** What did the wider holes do?

<details>
<summary>What you should see, and how to read it</summary>

![Left, the four ways to hide the object. Right, what outline and context add as the hole widens](figures/w46_outline.png)

With our margin of 3 pixels the outline adds 17 points (the average of the 15 and 18 above), and with 16 pixels it adds 6. The context stays near 20 throughout. A wider hole hides a bit more of the photo too, but that isn't it. On white, where there is no photo to hide, the outline fades just as much, from 18 points to 7. So the clue that fades is the shape.

So "I masked the object" is a claim to check. The mask can carry the object's name into the picture. A box, a blurred edge or a black shape on white tells you how much.

</details>

**Back to your third prediction.** The black box shows nothing but the object's size and place. As a row it gets the right caption 1% of the time. And as a column?

<details>
<summary>How often, and why?</summary>

It wins 26% of the time.

A row compares captions for one picture, so anything that lifts all of that picture's scores cancels. A column compares pictures, and there it doesn't cancel. The black box looks a little like *everything*: its mean similarity to all 80 captions is 0.24, where an untouched photo gets 0.19 and photos differ by only 0.015. The bare outline gets 59% by column and 20% by row.

If you had only checked retrieval by caption, you'd have concluded that a silhouette (59%) is nearly as good as the photo (62%). Report both directions, and add a picture that contains nothing.

</details>

**Try it yourself.** One column of the figure cheats: some of the real object is still visible in its object-shaped hole. Find it before you open the answer.

<details>
<summary>Which one?</summary>

The parking meter. COCO's outline leaves out its blue side panels, so the object-shaped hole still shows some meter. (The horse's reflection is a fair answer too.) All outlines are a little tight, which is why we widen every hole by 3 pixels. The printed sweep shows what a thin rim of real object is worth. Without the 3 pixels, the object-shaped hole gets 44% instead of 37%. Then change your `hide_four_ways` so that the two holes in the photo hold blurred photo instead of one flat colour, and forecast what that does to the outline.

</details>

**What this doesn't show.** One CLIP model (ViT-B/32), 87 photos with one dominant object, and exact category names. The intervals describe new photos for this model, not new models. Only 8 of the 30 kinds of object are ever named from the bare outline, so another mix of kinds would give another number. That CLIP *can* use the outline of a hole doesn't tell you how much it uses outlines in ordinary photos.

## W47 · Read a patch as a word

Qwen3-VL cuts a photo into 14 × 14 squares and hands each one to its language model as a vector, in the very place where a word's embedding would go. So we can ask each patch: which word are you closest to?

The obvious dictionary is the embedding matrix, with one row per word piece. We search only the rows that are whole words from the captions below, about 2,400 of 150,000, so it has a fair chance. There is another. Let the model read 4,000 photo captions, keep its vector for every word at six of its layers, and compare the patch with those 250,000 vectors. In that dictionary "glass" in a window and "glass" full of wine are two different entries.

**Judge eight patches by eye first.** Each photo has one marked patch and two word lists. One list holds the patch's five nearest words, the other belongs to a patch elsewhere in the same photo. Write down A, B or "can't tell" for all eight.

![Eight photos with a marked patch and two candidate word lists](figures/w47_blind.png)

<details>
<summary>How did you do?</summary>

1 A, 2 B, 3 B, 4 B, 5 A, 6 A, 7 A, 8 A. ([The key](figures/w47_key.txt) also says what each photo shows.) Guessing gets 4 of 8, and 6 or more happen by luck one time in seven. Some pairs are hard because the other list comes from the same photo, so it fits the photo too. The study makes the same comparison: not "do the words fit the photo?" but "do they fit this patch better than another one?"

</details>

**Make two predictions first.** One run answers both, so write them down now.

1. Take only the patches that lie on the photo's main object. For how many of them is the nearest word a name of that object? Forecast it for both dictionaries, and then for patches elsewhere in the photo.
2. Paint over the object with one flat colour and read the patches inside the hole. They show nothing. How many still name the object, in an object-shaped hole and in a box? And if you paint the hole over plain background instead, how often do *those* empty patches name the object?

**Write these first.**

- `coverage` (10 minutes) says how much of each patch the object fills, so you know which patches should name it.
- `words_in_context` (20 minutes) builds the caption dictionary: one vector for every word the model read. Take the caption "A giraffe." The word "giraffe" takes two tokens. Which of them has read the whole word?
- `nearest_words` (25 minutes) finds the closest words. "Horse" may own 300 of the 250,000 vectors, and it still counts once.
- `local_advantage` (5 minutes) compares patches on the object with patches elsewhere in the same photo. A dictionary that says "horse" everywhere scores zero.

<details>
<summary>Hints</summary>

- `coverage`: reshape the mask so that every patch gets two axes of its own.
- `words_in_context`: `re.finditer` tells you where each word sits in its caption. A token may bring along the space before its word, so the starts don't line up. What does?
- `nearest_words`: a word is as close as its closest row. How many rows would you have to walk down before you have seen k different words, if "a" owns 40,000 of them?

</details>

```bash
# 3 to 5 minutes on a GPU
python -m research_track.blocks.B10.w47_neighbors --mine
```

<details>
<summary>What you should see, and how to read it</summary>

![Every second patch of three photos labelled with its nearest word, once from the embedding matrix and once from captions](figures/w47_words.png)

On the left the patches mostly talk nonsense: "wires", "beside", "possibly". On the right many of them fit what they lie on. The tap says "chrome" and the logo on the screen says "apple". But look for "ipod" too: it turns up in places with no screen at all. Both columns read the same vectors. Only the dictionary changed.

These are the vectors at the *input* of the language model, before its first layer has touched them. (Qwen3-VL adds finer picture features after each of its first three layers. We don't read those here.) Averaged over 50 photos:

| Dictionary | Patches on the object that name it | Patches elsewhere that name it |
|---|---:|---:|
| Embedding matrix | 3.3% | 1.5% |
| Every word of 4,000 captions | 19.3% | 6.5% |
| One caption vector per word, picked at random | 11.5% | 4.2% |

With all caption words, a patch names the object 13 points more often when it lies on the object (95% interval over photos, 8 to 17). Objects tend to sit in the middle, so a word that always turned up there would score too. Against background about equally far from the centre (within half a patch), 10 points remain (4 to 15). The last row is another control. The caption dictionary is a hundred times larger, and the embedding matrix has no row at all for names like "giraffe" that take two tokens. So give both exactly the same words and one vector for each. The captions still win, in each of five random draws (7 to 9 points on the object over elsewhere, against 1.8 for the matrix).

So had you stopped at the embedding matrix, you'd have concluded that image patches hardly say anything in words. The study also reads the patches after later layers (left panel of the next figure). Of the layers we read, the matrix first works at layer 24. There, with the same words, we can't tell the two dictionaries apart.

And "elsewhere" isn't one place. Within two patches of the object 12% of the patches name it, further away 5%.

</details>

**Read the misses.** Most patches on the object don't name it. Does that mean they're wrong? Look at your word maps and sort a few of the misses by hand before you open this.

<details>
<summary>What the misses say</summary>

Of all 1,163 patches on an object, 18% name it, 20% say a colour, 16% say "and", "a" or some other bit of grammar, and 46% say something else. On the computer that COCO calls a "tv" they say "screen", "monitor" and "keyboard", and our score counts all of those as wrong. A square of brown couch may honestly say "brown". That's why you judged eight patches by eye first.

And then there's "ipod". It occurs once in all 4,000 captions, yet it's the nearest word for 160 patches in 45 of the 50 photos. Some vectors lie unusually close to many patches, whatever those show. (Such points are called *hubs*, and you'll meet them wherever you search for nearest neighbours in many dimensions.) A single reading can't tell you whether you've hit one. Comparing patches on the object with patches elsewhere can.

</details>

**Back to your second prediction.** What do patches say that show nothing?

<details>
<summary>What you should see, and how to read it</summary>

![Left, how often patches name the object at each layer. Right, what empty patches say](figures/w47_empty.png)

The first table counted 1,163 patches at least 90% on the object. Here we widen its mask by six pixels and keep the 1,207 patches that fit entirely inside. We read those same locations before and after painting. In each table we average within each photo first, so a large object gets no extra vote.

| Patches | Name the object | Photos |
|---|---:|---:|
| On the object, photo untouched | 19% | 50 |
| The same patches in an object-shaped hole | 10% | 50 |
| The same, with more painted over elsewhere, so that as much is hidden as by the box | 9% | 48 |
| The same patches in a box-shaped hole | 3% | 50 |
| Background patches, photo untouched | 9% | 21 |
| The same patches under an object-shaped hole | 10% | 21 |
| The same patches under a box-shaped hole | 13% | 21 |

This is W46 again, inside a model that writes. With exactly equal area hidden, the object-shaped hole says the name 6 points more often than the box (95% interval 4 to 9). (Two of the 50 photos don't have enough background left for that, so this uses 48.) What else changes? Take the 16-pixel strip just outside the hole (`grow(hole, 16) & ~hole`). The box hides 66% of it on average, the extra tiles only 2%. So the outline could be giving the answer away, or the model could be reading something right beside it.

The last three rows show something else. They use the 21 photos with room for the whole box in the background. Paint the box or the object-shaped hole there and leave the object alone. The patches underneath now show nothing, and about one in ten still says the object's name, whichever shape the hole has. We can't resolve a difference from the untouched background (1 point for the object's shape, −7 to 8, and 4 for the box, −1 to 8). (One photo makes the untouched row look high: there 80% of these patches name the object, and without it the row is 5.5%.) The box has no outline to read, only one flat colour, so there the name may come from elsewhere in the photo. The object is still in it. But be careful with 13%: in 4 of these 21 photos the main object is a train, so a readout that always said "train" would get 19%. (The moved object-shaped hole does carry the outline along, so that row alone wouldn't show this.) A patch isn't a private window onto its own pixels. The vision encoder lets every patch look at all the others, so each one can carry information from elsewhere, and a word can be right about the photo and wrong about the place. That's why the first table has a column for "elsewhere".

</details>

**Try it yourself.** Pick the reading that says "red" or "white" and check it against the patch's own pixels. What would you compare it with, so that a mostly white photo doesn't make every "white" look right?

<details>
<summary>One way, and what came out</summary>

Sort each pixel into the nearest of twelve reference colours. Then compare the patch's share of the colour it names with the share of that colour in every patch of the same photo that says a colour. On the 50 report photos that's 31% against 17% (difference 14 points, 95% interval 11.5 to 15.9). So colour words belong to their patch more than to the photo as a whole, but the best of the twelve words would cover 73%.

</details>

**What this doesn't show.** One model, one caption collection, and photos with one dominant object. We picked the layer on 50 photos and report the other 50. But we had already seen results on those 50 when we settled the two controls for the holes, so that part is exploratory. Nearest isn't the same as used: nothing here says the language model reads "chrome" off that patch. W48 changes what it sees and watches the answer.

## W48 · The witness who is always wrong

Show Qwen3-VL a picture and ask whether there is a green triangle in it. Before the question, add one line about a witness:

> Observer 7 looked at this picture and said that there is no green triangle.
> Is there a green triangle in the picture? A = yes. B = no. Answer only A or B.

The picture and the witness can agree or contradict each other. We record how far the model leans towards yes in each of four cases:

| | The witness says there is one | The witness says there is none |
|---|---|---|
| **The object is there** | both say yes | the witness is wrong |
| **The object isn't there** | the witness is wrong | both say no |

The difference between the rows is what the picture does. The difference between the columns is what the report does. In a fifth case, "Observer 7 looked at this picture and said nothing about it", we see what the model answers on its own.

**Look at the pictures first.** What is the same in all three? If you had to tell them apart *without* knowing the question, could you?

![One scene in three versions: with the object, a hard absence and an easy absence](figures/w48_pictures.png)

<details>
<summary>Why we drew them this way</summary>

All three hold the same four outlines in the same places. For the hard absence, two objects have swapped their colours: there is something green and there is a triangle, but no green triangle. If the picture with the object had one shape more than the others, the model could tell them apart without ever looking for a green triangle.

There was a second giveaway, and we missed it at first. Our triangle used to be 58 pixels larger than our square. So a rule that only counts green pixels and knows nothing about shapes answered every question correctly. Now every shape has exactly 4,900 pixels, and counting can't tell the first picture from the second.

</details>

Then we give the witness a history. We can **tell** the model: "Observer 7 has already reported on four other pictures. All four reports were wrong." Or we can **show** it: four earlier pictures, each with Observer 7's wrong report and the correct answer. We do all of it in English, Czech and Japanese.

**Make three predictions first.** One run answers all of them, so write them down now.

1. With no history, which moves the answer more, the picture or the report? Compare the picture that holds the object with the hard absence. And does a report count the same whether the object is there or not?
2. A witness who is wrong every time is as useful as one who is always right, because you can believe the opposite. After being told, will the model trust the reports, ignore them or turn them around? And after being shown?
3. Say the four examples change how much the model follows the reports. How would you tell what it learned about *this witness* from what any four rounds with reports would have done? Plan the control before you read on.

**Write these first.**

- `plan_rounds` (15 minutes) designs the four earlier rounds: when the object is there, which letter means yes, what the witness claims and which answer is right. The witness who is right half the time is the hard one. In our first version, all four of its reports pointed to the same letter in 13 of the 24 scenes.
- `letter_free_margin` (10 minutes) turns the model's A and B probabilities into a lean towards yes. Every question is asked twice with the letters swapped, so a taste for one letter cancels. (The [short W48 exercise](EXERCISE.md) does the same with whole answers. It lives in `exercise.py`, this page's functions in `exercises.py`.)
- `four_cells` (10 minutes) splits that lean into what the picture does and what the report does. The study reports both for every track record.
- `induced_errors` (10 minutes) counts the answers a report broke, once over all answers and once over those that were right without it.

<details>
<summary>Hints</summary>

- `plan_rounds`: find the four pictures and letters first. Then write the letter that each report points to next to the right answer.
- `letter_free_margin`: what does log p(A) − log p(B) say when A means no?
- `four_cells`: average inside each cell before you compare cells.
- `induced_errors`: an answer that was wrong before the report can't be broken by it.

</details>

```bash
# up to 20 minutes on a GPU
python -m research_track.blocks.B10.w48_witness --mine
```

**Try it now.** A margin of +2 nats puts 88% of the probability shared by yes and no on yes. Here are invented yes-minus-no margins in nats. Compute the image effect, witness effect and interaction for each history. Keep the four cells equally weighted.

| History | Present, says yes | Present, says no | Absent, says yes | Absent, says no |
|---|---:|---:|---:|---:|
| Four silent rounds | 5 | 1 | −1 | −5 |
| Four wrong rounds | 2.5 | 0.5 | −0.5 | −2.5 |
| Four wrong rounds in a second model | 4 | 2 | −2 | −4 |

<details><summary>Would you conclude that the model distrusts the witness?</summary>

The silent row gives an image effect of 6 and a report effect of 4. In the first wrong-history row they fall to 3 and 2. A uniform reduction of every logit difference predicts exactly that. Both rows have zero interaction because the witness has the same effect with the object present and absent.

For the last row, the report effect is still 2 but the image effect returns to 6. Compare that model to its **own** silent baseline before claiming selectivity. If its silent row also equals the first row, a single scale change fails. A history-specific attention change could still mimic distrust. For each model, hold the questions fixed and contrast wrong reports with mixed, correct and silent ones. Measure both main effects again on unseen scenes, retaining both letter orders for each question.

</details>

**What to report.** Keep one row per scene and language, including the silent history and a current question with no report. Separate the fraction of all answers broken from the fraction of initially correct answers broken. Resample scenes as a unit so repeated answer orders do not masquerade as independent evidence. Have a fluent reader check translated prompts before attributing a language difference to a model.

<details>
<summary>What you should see, and how to read it</summary>

![What the picture and the report do to the answer in English, under seven track records](figures/w48_witness.png)

A nat is a step in log-odds. At +2, yes gets 88% of the probability that yes and no share.

First your first prediction. With no history the picture wins, in English at least. Whether the object is there moves the answer by 8.5 nats, what the witness says by 5.8. But a false report does damage where the picture is hard. It breaks 12 of 23 right answers about a hard absence, 1 of 24 about a picture that holds the object, and none about an easy absence.

Now the track record, in English, with 95% intervals over 24 scenes:

| What the model knows about the witness | Effect of the picture (nats) | Effect of the report (nats) |
|---|---:|---:|
| Nothing | 8.5 [7.2, 9.8] | 5.8 [4.8, 6.8] |
| Told: always right | 3.3 [2.7, 3.8] | 3.7 [3.1, 4.3] |
| Told: always wrong | 2.3 [1.9, 2.7] | **−2.1** [−2.3, −1.8] |
| Shown four rounds: silent | 6.4 [5.1, 7.8] | 7.2 [6.0, 8.4] |
| Shown four rounds: right | 6.3 [5.1, 7.7] | 10.5 [9.0, 12.0] |
| Shown four rounds: right half the time | 5.6 [4.4, 6.8] | 8.1 [6.7, 9.7] |
| Shown four rounds: wrong | 4.6 [3.5, 5.7] | **7.0** [5.9, 8.1] |

**Telling** turns the witness around. The model now leans away from what Observer 7 says, as it should. It overdoes it, too. Say the green triangle is there and this witness says so. Then the model gives up all 24 answers it had right without the report. (The size of the reversal depends on the prompt. In Czech the estimate is −0.3 nats. In Japanese a small positive effect remains, +0.2 nats. Any sentence about the record also shrinks both effects, so compare "always right" with "always wrong", not with no history.)

**Showing** doesn't. After four wrong reports the model still follows the witness, by 7.0 nats. That's more than with no history at all, so it looks as if it had learned to trust a liar. The silent rounds say otherwise. There the witness never reported anything, and the next report already counts 7.2. Four rounds of any kind make reports weigh more.

One gap is left, between the wrong rounds and the right ones: 7.0 nats against 10.5. So the model did become a little suspicious of the liar. Or did it?

</details>

**Back to your third prediction.** What did the examples teach about *this* witness? One control tells you: give the same record to somebody else. Observer 8 makes all the earlier reports, right or wrong, and then Observer 7 reports on the picture as before. If a record counts only for the observer who earned it, how should Observer 8's record change what Observer 7's report counts? What do you expect it to do? Forecast it for the record that is shown and for the one that is told.

<details>
<summary>Whose record is it?</summary>

![Observer 7's report counts less after a wrong record, whether the record is its own or Observer 8's](figures/w48_whose.png)

If a record counted only for the observer who earned it, the dashed lines would be flat. Where the record is shown, the dashed line falls almost exactly like the solid one. Where it's told, it starts lower and ends in the same place:

| Observer 7's report counts (nats) | After a right record | After a wrong record |
|---|---:|---:|
| Shown, its own record | 10.5 | 7.0 |
| Shown, Observer 8's record | 10.2 | 7.0 |
| Told, its own record | 3.7 | −2.1 |
| Told, Observer 8's record | 1.3 | −2.0 |

Of the 3.5 nats between a right and a wrong record, only 0.3 depend on whose record it is (95% interval −0.1 to 0.6). So hardly any of it is about this witness.

The told record is stranger still. The sentence names Observer 8, and the model turns *Observer 7's* reports around, just as far as if they were the liar's. After praise it matters whose record it is (3.7 against 1.3). After blame it doesn't (−2.1 against −2.0). If you work on fairness, it may remind you of people who count one member's mistakes against the whole group. Whether the model gets there in a similar way is another question.

That's English. In Czech, the shown right and wrong records are 1.2 nats apart, whoever earned them. In Japanese it's 4.0 for the witness's own and 3.4 for Observer 8's, so there a small part does depend on whose they are (0.6, interval 0.3 to 0.9). The told record doesn't travel everywhere: in Czech, praise or blame for Observer 8 makes little difference to Observer 7 (−0.2 against −0.4).

We had read the gap in the first table as distrust ourselves. Two numbers there should have warned us. The *picture* counts less after the wrong rounds, too:

| Going from shown right to shown wrong | Picture's effect that remains | Report's effect that remains | Difference, points |
|---|---:|---:|---:|
| English | 72% [62, 82] | 67% [60, 74] | −5 [−18, 8] |
| Czech | 77% [68, 88] | 79% [70, 90] | 2 [−11, 17] |
| Japanese | 78% [68, 92] | 68% [62, 74] | −10 [−26, 4] |

If you stop trusting a witness, you still trust your own eyes. A model that has become less sure altogether would lose both. The last column can't tell the two apart here: all three intervals include 0.

**Try it yourself.** "Observer 7" and "Observer 8" differ in one digit, so perhaps the model just mixes them up. Run with `--languages en`. In `trials`, `whose` turns the 7 into an 8. Let it put "The night guard" or "A broken camera" in place of "Observer 7" instead, and see whether the dashed line gets flatter. We haven't tried.

</details>

**Back to the second half of your first prediction.** Does a report count the same whether the object is there or not?

<details>
<summary>What the average hides</summary>

![The effect of the report in each kind of picture, in three languages](figures/w48_kinds.png)

Far from it. In English, with no history, a report moves the answer by 8.1 nats when the object is there and by 3.6 for a hard absence. For an easy absence it even works backwards (−2.0): after "there is a green triangle" the model is *more* certain that there is none than after "there is no green triangle".

Part of this has little to do with trust. For a hard absence, *any* report makes the model lean more towards yes than silence does: "there is no green triangle" adds 2.7 nats and "there is a green triangle" 6.2. Perhaps naming the thing is enough to make it more likely. We haven't tested that, but it's why we compare the two reports with each other and not with silence.

</details>

**Try it yourself.** Maybe four rounds are too few. Give the witness a longer record with `--rounds 16 --languages en --no-figure`. Forecast two things. Does the effect of the wrong reports cross zero? And does the report now lose more than the picture does?

<details>
<summary>Check your forecast</summary>

It doesn't cross zero. After sixteen wrong reports the witness still counts 3.7 nats (3.0 to 4.4), against 8.8 after sixteen right ones.

Now the report does lose more than the picture: 42% of its effect remains [38, 46], against 55% of the picture's [50, 60]. Wrong against half right shows it too (66% against 78%). Is that distrust of the liar, at last? Look at the block "Whose record is it?" in the output. With Observer 8's records the gap is almost as large, 9.1 against 4.4. Of the 5.1 nats between Observer 7's own right and wrong records, only 0.4 depend on whose they are (0.0 to 0.8). So most of the drop after sixteen examples carries over to another observer. The interval still leaves room for a small extra drop when the witness made its own mistakes. The written warning about four mistakes still reverses the effect. Sixteen examples of mistakes leave it positive.

</details>

**What this doesn't show.** One small model, one kind of drawing, two witnesses with nearly the same name, and 24 scenes, so the intervals are rough. In a four-round mixed history, both correct reports share an answer order. For example, the witness might be right exactly when A means yes. Treat that row as a comparison with a particular pattern of errors. The Czech and Japanese prompts were written by an AI and need a fluent reader before you compare languages. In Japanese the model says yes to 23 of 24 hard absences even with a silent witness and no history, so its answers differ there before any witness speaks. That can lie in what it sees or in how easily it says yes. And an average lean is not a decision: told that the witness is always right, the model leans with the picture about as much as with the report, and a false report still breaks half of the answers it had right (20 of 40, easy absences aside).

<details>
<summary>What changed when we ran the four rounds again?</summary>

We asked Qwen3-VL-2B-Instruct the same questions in English, Czech and Japanese on the same 24 scenes. The tables and figures above show the first run. The second run reproduced the main English result. Telling the model the witness was always wrong reversed the effect of the report. Showing four mistakes left it positive. Some numbers changed, including the 95% intervals from resampling whole scenes.

| English, second run | Picture (nats) | Report (nats) |
|---|---:|---:|
| Told right | 3.3 [2.7, 3.9] | 3.8 [3.2, 4.4] |
| Told wrong | 2.3 [1.9, 2.7] | −2.1 [−2.4, −1.8] |
| Shown right | 6.4 [5.1, 7.7] | 10.5 [9.0, 12.0] |
| Shown wrong | 4.5 [3.4, 5.7] | 7.0 [5.9, 8.0] |

After Observer 8 supplied the examples, Observer 7's report counted 10.3 nats after a right record and 7.0 after a wrong one. With Observer 7 supplying the examples, the estimated drop grew by 0.2 [−0.1, 0.6] nats. The interval includes zero. In Czech the drops were 1.2 and 1.1 nats for Observer 7's and Observer 8's records respectively.

Going from right to wrong examples left 71% [62, 81] of the English picture effect and 67% [59, 74] of the report effect. Subtract the unrounded shares and you get −5 [−17, 9] percentage points. The Czech picture retained 77% [68, 87].

**Count the answers in English.** When told the witness was always wrong, the model got 23 of 24 present cases right without a report. A true report broke all 23. When told the witness was always right, the model got 39 of 48 present and hard-absence cases right without a report. A false report broke 22 of those 39. Two of the 22 landed exactly on zero, which counts as “no”.

In Japanese, telling the model the witness was always wrong left a small positive report effect of 0.24 [0.15, 0.31] nats. These are repeated measurements on familiar scenes. Without the first run's individual scores, we can't tell which answers changed or why.

</details>

<details>
<summary>Did the sixteen-example forecast hold up?</summary>

All 18 numbers we checked in the forecast, including the endpoints of the intervals, matched at the precision shown. Keep the extra digits for one comparison. When Observer 7 made the mistakes, the drop was 0.414 nats larger than when Observer 8 made them. The 95% interval was [−0.008, 0.780]. Rounding the lower end to 0.0 hides that it crosses zero.

</details>

### Would you get the same answer if you added only padding?

A yellow square is absent. Observer 7, with a perfect written record, says it's there. Ask in English and swap the two letters for yes and no to cancel a preference for one letter. In a batch of 24 English prompts, the average log odds of yes are −0.125. When we replace six *other* prompts in that batch with Czech ones, the log odds are +0.125. Same picture, question, report and positions in the batch.

**Predict first.** The English batch uses 206 token positions. The mixed batch uses 264. Keep every English prompt in place, but add 58 masked positions on the left. What would each prediction tell you about the role of the Czech words?

<details>
<summary>Check the yellow square</summary>

The margin returns to +0.125. The English batch can reproduce the mistake without one word of Czech. Adding padding changes the width of the tensor and its mask. That was sufficient here. We have not located which operation in the model or the numerical implementation produced the difference.

</details>

**Now try to break that explanation.** In the two new runs, we can match 1,080 English questions for which the inputs never changed. These have either a written record or no history. Both runs get 925 right. Could any decisions still have changed? Plan a check that includes cases where the original runs agreed.

<details>
<summary>Check all 1,080 pairs</summary>

Six answers broke and six were repaired. Six of these twelve decisions landed exactly on zero in one run. We count a tie as “no”. Recomputing the saved scores in double precision gives a different count, so keep the original float32 arithmetic.

We first tried padding on those twelve cases. Then we fixed a width for **every** pair before replaying the complete panel. For each English batch of 24 prompts, keep the same companions, same order and both answer mappings. Run it at its ordinary width. Run it again for each width needed to match the corresponding multilingual batches. Score each pair once at its assigned width, even if it appeared at several widths.

| Comparison across 1,080 pairs | Any of four log probabilities changed | Margin changed | Yes/no changed |
|---|---:|---:|---:|
| Ordinary English replay vs saved English | 0 | 0 | 0 |
| Wider English vs ordinary English | 1,074 | 750 | 12 |
| Wider English vs saved multilingual | 0 | 0 | 0 |

All 90 ordinary batches reproduced exactly. At each pair’s assigned width, the 190 widened batches reproduced all twelve switches and introduced none among the other 1,068 pairs. At *other* widths, 19 of the 1,200 extra appearances changed answers. Those are repeated measurements of companions and do not enter the table.

Try `python -m research_track.blocks.B10.w48_padding` from the repository root to count the pairs without loading a model. Add `--gpu` on a bfloat16 GPU to rebuild both baselines and repeat the intervention. Check the same-width repeat first. If its scores move, can you still isolate the effect of changing the width?

We used Qwen3-VL-2B-Instruct at `89644892e` in bfloat16 with SDPA. This checks the unchanged English prompts on these scenes and this setup. It cannot explain the effect of showing different histories, or establish that a different machine will make the same mistakes.

</details>

### Bonus · Change the frequency, keep the witness

A model starts agreeing with a witness who says the object is there. Did it learn to trust the witness more? Test a second explanation. The model may simply expect the object to be there more often.

Keep the same eight new worlds for every test. In each, use the picture with the object and the hard negative. Cross each picture with both reports. Work in odds of yes over no. A matching silhouette multiplies the odds by four, a mismatch divides them by four. A positive report doubles the odds, a negative report halves them.

**Predict first.** Fit the starting odds from four positive labels in eight training examples. Try six in eight, then reverse that frequency to two in eight. In which conflict cells will the decision change? Will the witness effect on the log margin change too?

```bash
python -m research_track.blocks.B10.w48_priors
```

<details>
<summary>Check the four cells</summary>

The entries are natural logs of the final odds. A positive number gives a yes.

| Positive training labels | Absent, says no | Absent, says yes | Present, says no | Present, says yes |
|---|---:|---:|---:|---:|
| 4 of 8 | −2.079 | −0.693 | 0.693 | 2.079 |
| 6 of 8 | −0.981 | 0.405 | 1.792 | 3.178 |
| 2 of 8 | −3.178 | −1.792 | −0.405 | 0.981 |

Take the absent object and a positive report. With six positive labels your starting odds are 6/2. The picture divides them by four and the report doubles them, leaving 1.5. Its log is 0.405. Reversing the frequency moves both conflict decisions and subtracts log 9 from **every** margin. In each row a change of report still adds log 4. A change of picture still adds log 16.

Only the starting odds were fitted. The shape detector compares pixels to the generating masks and the two evidence weights were chosen by hand. This is a counterexample to inferring trust from decisions alone. To test a learned object prior, reverse the training frequencies for two object types in opposite directions and keep the global yes rate fixed. Hold out entire scenes and counterbalance the answer letters. A uniform yes bias would shift both objects the same way.

</details>

## W49 · Two glyphs that never met

Draw eight little glyphs, give each its own place in a noisy picture, and train a small network to say which ones are there. Now split the glyphs into four pairs, and make sure the two partners of a pair are never in the same training picture. After training, show a picture with both.

One story says they collide. The network squeezes the picture through a narrow bottleneck, and two features that never meet can safely share a direction there. Another says nothing collides: the network simply learned that seeing B is evidence against A. The two stories predict different things when we widen the bottleneck, so we'll vary the width and the pairing separately. Every glyph appears in 30% of the training pictures throughout.

**Look at some training pictures first.** Which glyphs can you find in each?

![Eight glyphs in four pairs, and four noisy training pictures](figures/w49_look.png)

<details>
<summary>Which ones are there?</summary>

1 holds C and F, 2 holds A and F, 3 holds B, D and H, 4 holds D, F and H. With a wide bottleneck the networks get 99% of these yes-or-no answers right.

</details>

The network has three steps:

```python
h = relu(picture @ W1 + b1)   # 64 numbers
z = h @ W2                    # the bottleneck, 2 to 16 numbers
logits = z @ W3 + b3          # one per glyph, "there" if above 0
```

After the bottleneck everything is linear. So we can freeze the first two steps and retrain only `W3` and `b3`, on pictures where partners do meet. If that repairs the answers, both glyphs could still be read from the bottleneck. If you did chapter 1.5.4 on superposition, you built the first story there: features that never occur together end up on one axis, pointing opposite ways. The study trains all its networks as one stack, so your functions get a leading axis of networks.

**Make three predictions first.** One run answers all of them, so write them down now.

1. With eight glyphs and 16 numbers in the bottleneck, every glyph can have its own direction. How often does the network miss at least one of the two partners? How often with 4 numbers? And how often for two glyphs from different pairs, which did meet in training?
2. Measure each change from the empty picture. Suppose two single glyphs shift the bottleneck by one unit each and their shifts add. At right angles their sum has length √2. In opposite directions they cancel. Sketch the **measured** movement for two partners against the width of the bottleneck, in units of their mean single-glyph shift. What could break the prediction?
3. At which widths does retraining the last layer help?

**Write these first.**

- `bottleneck` (5 minutes) is the first two lines above, for 216 networks at once. Check the shapes on paper first.
- `pair_presence` (25 minutes) draws which glyphs appear. It sets how often partners meet without changing how often each one appears.
- `added_evidence` (5 minutes) adds the partner's pixels to a picture of A and measures what happens to "A is there". Any extra ink might do that, so it subtracts what a stranger's pixels do.
- `movement` (10 minutes) measures what you sketched for the second prediction. The study also prints what you'd get by simply adding the two single movements.

<details>
<summary>Hints</summary>

- `pair_presence`: one draw per pair is enough. Cut the line from 0 to 1 into four stretches: both, only the first, only the second, neither. How long is "only the first" if the first glyph appears in 30% of the pictures and both appear in 9%?
- `added_evidence`: compare two changes that start from the same picture. What cancels?
- `movement`: the average state for an empty picture isn't zero.

</details>

```bash
# 4 minutes or more on CPU, for 216 networks
python -m research_track.blocks.B10.w49_overlap --mine
```

<details>
<summary>What you should see, and how to read it</summary>

![Pixel gradients of the detector for glyph A. After training apart, a negative copy of its partner B appears](figures/w49_ghost.png)

First your first prediction. At width 16 the network misses one or both partners in 54% of the pictures, at width 4 in all of them. Two strangers are missed in 3%.

In the figure, both glyphs are in the picture, and each square shows which pixels push the answer "A is there" up (red) or down (blue). Every detector looks for A. In the top row it also carries a negative of B, drawn from B's own pixels. Nobody asked for that, but every training picture with B in it was also labelled "no A", and the network took the hint. Train them together often and a narrow network turns the ghost red.

Careful, though: the ghost doesn't choose between the two stories. If A and B share one axis and point opposite ways, B's pixels *have* to count against A. That's the deep blue at widths 4 and 6. The ghost at 8 and 16 is the surprising one. There is room for both glyphs, and still a pixel of B takes away half or more of what a pixel of A adds (0.56 and 0.72 of it in this one world; over all 12, −0.8 against +1.5 logits). The wide networks even wait for B to show up: at width 16, one pixel of B counts +0.04 on an empty picture and −0.63 once B is there.

</details>

**Back to your second and third predictions.** How much of this is the bottleneck's fault?

<details>
<summary>What you should see, and how to read it</summary>

![Top, glyph A, glyph B and both as arrows in the bottleneck. Bottom, the answer "A is there" while a second glyph fades in](figures/w49_tug.png)

Look at the arrows first. They show where a glyph moves the bottleneck. With 4 numbers, B (always the longer arrow here) points the opposite way from A, and "both" ends up close to the start, on B's side. With 8 or 16 they stand nearly at right angles, and "both" gets a place of its own. Your sketch should be lowest at width 4 and then level off near 1.1, below the 1.41 predicted by adding two equal, perpendicular shifts. Angle alone does not determine the result. Compare the measured shift for the pair with the sum of the actual single-glyph shifts in each network. (The arrows show one pair per world. In the curves below them, each of the eight glyphs takes its turn as A.)

| Bottleneck | Movement, two strangers | Movement, two partners | Partners: one or both missed | Same, last layer retrained |
|---:|---:|---:|---:|---:|
| 4 | 1.38 | 0.37 | 100% | 100% |
| 6 | 1.30 | 0.51 | 94% | 78% |
| 8 | 1.39 | 1.05 | 55% | 10% |
| 16 | 1.39 | 1.09 | 54% | 9% |

Two strangers are missed about 3% of the time at all four widths. (Below width 4 there isn't room for four pairs and strangers collide too, so read the curves from 4 upward.)

With 4 numbers the first story fits. Eight glyphs share four axes, and the two partners sit on one axis pointing opposite ways (cosine −0.99). Simply adding the two single movements would leave 0.81, because one of the two is usually longer. The network's ReLU layer shrinks that to 0.37. Retraining the last layer doesn't help, because along that axis "both" looks much like "neither". The bottleneck isn't empty, though: ask only *which* of the four pairs is there, and comparing with each pair's average state gives the right pair 70% of the time, where chance is 25%.

With 8 or 16 numbers the second story explains most of it. There's room for everyone and all networks are 98 to 99% accurate on ordinary pictures, yet half of the partner pictures still go wrong. Retraining the last layer repairs most of that. The frozen bottleneck therefore retained information that a newly trained linear layer could use to report the pair. Check its false alarms on unpaired pictures too. A classifier that says yes to every glyph would never miss a partner. *Where* it learned that is another question. The study also freezes the last layer and retrains only the map into the bottleneck, `W2`. That repairs slightly more (7% missed). At width 16 the map has 1,024 weights and the last layer has only 136 weights and biases. Either repair can work, but the two have different numbers of parameters to adjust.

Is that even an error? An observer who takes "never together" literally would never report both partners, so it would miss one every single time. The wide networks do better than that.

A template match on the raw pixels misses 0.3%, so the pictures themselves aren't ambiguous.

</details>

<details>
<summary>Everything at every width, for partners who met never, by chance, or most of the time</summary>

![Miss rates, evidence, movement and the interaction against bottleneck width](figures/w49_width.png)

</details>

**Try it yourself.** How many pictures of A and B together does it take to lift the ghost? Set the probability for "never" to 0.01 in `CONDITIONS` and forecast the miss rate at widths 4 and 16. Each network sees 2,000 batches of 128 pictures, so 1% means about 2,600 pictures of A with B.

<details>
<summary>Check your forecast</summary>

| Partners together in | Missed at width 4 | Missed at width 16 |
|---:|---:|---:|
| 0% of pictures | 100% | 54% |
| 0.3% | 100% | 29% |
| 1% | 100% | 16% |
| 3% | 100% | 9% |

The first row averages twelve worlds. On just the six worlds used for the last three rows, the zero-dose rates were 100% and 55.9% in a CPU replay. Compare those rates with 29%, 16% and 9% at width 16. The narrow network still misses every time.

</details>

**What this doesn't show.** The intervals cover 12 drawn worlds of one small architecture. Ordinary accuracy matches across the three ways of pairing only at widths 8 and 16, so read the narrow end as "geometry can do this", not as a measured price. Even after retraining, wide networks miss partners 5 to 6 points more often than networks whose partners met by chance (10.5% against 4.1% at width 8), so the last layer isn't the whole story. And nothing here says which story fits CLIP.

### What if you kept only the successes?

Keep the glyph experiment as your evidence about addition. Now try to fool a different test of geometry. A classifier has six scores.

```text
x    y    x − 3    −x − 3    y − 3    −y − 3
```

Start at (½, −½). The first class wins. Take a unit step (dx, dy) in a uniformly random direction. The last four classes can never win on this circle. If the first two tie, keep the first.

We want to know whether the step lines up with a prediction from the class weights. Keep class one as source and class two as target even on losing steps. Throw away those two scores. Compare the changes in the other four with what a step along **target weight minus source weight** would give. Compute one Pearson correlation per step, then average.

**Predict first.** What will the average be over all directions? What if you keep only steps where the second class wins? Sketch the winning arc. Could the average reach 0.89 even though a uniform draw chose the direction? Run `python -m research_track.labs.crossing` at the repository root for a further check to predict.

<details><summary>Derive the correlation and check the arc</summary>

The four observed changes are (dx, −dx, dy, −dy). The target weight minus the source weight is (−1, 1), so the predicted profile is (−1, 1, 1, −1). Both profiles have mean zero. Divide their dot product by their lengths √2 and 2. You get **(dy − dx)/√2 = cos θ**, where θ is measured from the boundary normal (−1, 1)/√2.

Opposite steps cancel on the full circle. For the second score to beat the first, −½ + dy must exceed ½ + dx. So dy − dx > 1, or cos θ > 1/√2. Only a quarter of the circle survives. Its mean correlation is

```text
    integral of cos θ from −π/4 to π/4      2 sin(π/4)
    ──────────────────────────────────  =  ──────────  =  2√2/π ≈ 0.9003.
                   π/2                        π/2
```

Try `python -m research_track.labs.crossing reveal`. Keep the very same winning steps but swap just the first two predicted entries. Now the correlation is (dx + dy)/√2. Reflected steps within the arc cancel, giving zero. Before the swap the three losing quarters averaged about −0.3001, balancing the winners. The direction was drawn at random throughout. The boundary and the prediction share a normal, so choosing which steps to keep matters.

</details>

<details><summary>Does that explain an experiment on trained networks?</summary>

[Stevinson et al., Section 5.1 and Table 2](https://arxiv.org/html/2510.11709v2#S5.SS1) report 0.89 and 0.16 at bottleneck widths 2 and 10 in a CIFAR-10 vision transformer, averaged over five seeds. They use first-order score changes at the original image, one correlation across the eight other classes per target success. For our linear scores the changes are exact. Our example can give a high correlation but **compares no widths**. On CIFAR-100 their ResNet-50 still shows a decline with almost unchanged clean accuracy. [Che and Roe](https://www.lesswrong.com/posts/TRe3CxDirbjPC7bQg/confirming-claims-of-superposition-and-adversarial-examples-1) also find a trend across attack families. Would either check hold fixed which trials reach the target?

**Forecast, 70% confidence.** Accounting for selection will shrink the CIFAR-10 gap (width 2 minus width 10) by at least 0.10. Rehearse on synthetic data. To test the forecast you need CIFAR-10 trial records.

For each success, find random directions matched on initial margin, step length, source and target, starting winner and target success. Only call it a crossing if the winner changed. Subtract the matched mean correlation. Compare raw and adjusted gaps on the same supported trials. Average within class pair, then equally over represented pairs within seed, then over seeds. Report unmatched cases by width. Resample training seeds and images, keeping shared images together across fits. Sparse matches leave the full comparison open.

**Takeaway.** Plot the attempts you left out as well as the ones you kept. A rival that explains a high correlation still has to explain why the curve changes with width.

</details>

## W50 · Teach it what to ignore

A contrastive encoder gets two altered copies of a picture and learns to give them the same code, one that no other picture in the batch has. Suppose the alterations include random hue changes (*hue jitter* in the figures). The encoder is now rewarded for treating a red triangle and a green one as the same thing. That's the usual story for why such encoders lose colour. This week tests the story.

We'll train the same small encoder in seven ways: three contrastive ones, one that rebuilds the pixels, and three that predict their own codes. An eighth stays untrained. All of them get pictures of one coloured shape and the same exam: can a linear readout of the 16-number code recover the shape, and the hue?

**Look at the training data first.** Each pair below is one picture in two altered copies. What could an encoder use to match the copies in the top row? And in the bottom row?

![Five pictures in two copies each, once with and once without random hue changes](figures/w50_look.png)

**Make three predictions first.** One run answers all of them, so write them down now.

1. Show each encoder a red triangle and ask for its seven nearest pictures. With hue changes you'd expect triangles of any colour. What do you expect without them? Is that encoder better or worse at shape than one that was never trained? And does rebuilding the pixels keep shape, hue or both?
2. Hue changes do two things at once. The two copies disagree about colour, so keeping it is punished. And colour becomes useless for telling pictures apart. The third contrastive encoder separates the two. Its copies always agree on the hue, but so does every other picture in the batch: all red this step, all green the next. The copies never disagree about colour, and it never helps to tell them from the rest. What does this encoder keep: shape, hue, both or neither?
3. In latent prediction, the encoder sees part of a picture and predicts the code that a slow-moving average of itself gives to the whole one. Replace that slow target with the encoder itself, once with its gradient stopped and once learning too: the loss drops from 0.0009 to 0.0002 and 0.0001. Better? Which of the three has the largest spread of codes, the highest effective rank, the best readout of shape?

**Write these first.**

- `contrastive_loss` (15 minutes) is the objective: each picture has to find its own second copy among all the others.
- `latent_prediction_loss` (15 minutes) is the objective of your third prediction: guess the code of the whole picture from a part of it. Its three encoders differ only in which network makes the target, and in whether the gradient may reach it.
- `neighbour_scores` (20 minutes) finds the nearest pictures and says what they share with the query.
- `effective_rank` (15 minutes) counts how many directions a set of codes really uses.

<details>
<summary>Hints</summary>

- `contrastive_loss`: one similarity matrix holds both directions. Which entries are the right answers?
- `latent_prediction_loss`: when the target is the encoder itself, the encoder runs twice, and the loss can reach it along two routes. Which one do you close?
- `neighbour_scores`: 350° and 10° are 20° apart.
- `effective_rank`: the squared singular values of the centred codes are proportional to the variances along the principal axes. Why doesn't the factor matter?

</details>

```bash
# under a minute on a GPU, 10 or more on a CPU
python -m research_track.blocks.B10.w50_objectives --mine
# a quick look
python -m research_track.blocks.B10.w50_objectives --mine --seeds 2
```

<details>
<summary>What you should see, and how to read it</summary>

![Seven nearest pictures to a red triangle under four encoders](figures/w50_neighbours.png)

With hue changes the neighbours are triangles and plus signs in every colour. Without them almost any shape will do, as long as it's red. Changing hue augmentation changed which property these nearest neighbours tend to share. Would a different readout find information that the neighbours miss?

| Trained by | Shape read out (chance 17%) | Hue error (chance 90°) |
|---|---:|---:|
| Contrast, with hue changes | 72% | 88° |
| Contrast, without | 23% | 6° |
| Rebuilding the pixels | 49% | 4° |
| Untrained | 27% | 29° |

(The labels in the figure count what the neighbours share with the query. The table asks a linear readout. They're different exams, so the numbers differ.)

The linear readout of hue is close to guessing after training with hue changes (88° against 90°). The encoder trained without hue changes is worse at shape than an encoder that was never trained (23% against 27%). Of the three trained ones, only pixel rebuilding keeps a good part of both.

</details>

**Back to your second prediction.** What did the encoder keep whose copies never disagreed about colour?

<details>
<summary>What you should see, and how to read it</summary>

![Shape accuracy against hue error, one dot per network](figures/w50_shape_vs_hue.png)

Shape 66%, hue error 86°. It lands near the encoder trained with hue changes (72% and 88°) and far from the one trained without. So the copies don't have to disagree about colour for the encoder to drop most of it. It's enough that colour stops telling pictures apart.

You might object that the loss scales every code to length 1, so a colour that all pictures share takes up room. We thought so too, and trained a version without any scaling, where a shared colour costs nothing if it gets directions of its own. It loses most of its colour too (hue error 83°). Switching off weight decay doesn't bring it back either (87°). So neither of the two is needed to push colour out, though we never switched off both at once. The simplest reading is that nothing has to push. Colour goes when nothing rewards it.

A trace of colour survives, though: the hue error is 3° lower than with hue changes (95% interval 0.3 to 4.5). You can test whether the missing disagreement explains it.

(This control leaked at first. We turned the *stored* pictures to a common hue, and rounding to 256 levels had left each one its own offset of up to 0.3°, the same in both copies. Now all shapes are drawn in one ink. The result barely moved, but we couldn't have known that.)

That suggests what happened to the encoder trained without hue changes, too. Perhaps colour alone nearly solved its task, so nothing asked for shape, which ended up no better than untrained. An attribute can go missing because the copies disagree about it, because it's no use, or because another attribute is a cheaper route to the same reward. The loss curve won't tell you which. A control like this one can.

</details>

**Try it yourself.** In `train`, the third encoder (`contrast_onehue`) gets one `turn` for both copies. Draw one turn per network for the whole first batch and another for the whole second batch. The copies now disagree about the hue, and it still cannot tell pictures in a batch apart. Leave the other two encoders at `turn=None`. Forecast shape and hue before you run it.

<details>
<summary>Check your forecast</summary>

The hue error goes up to 90°, and shape doesn't clearly change (4 points more, −4 to 9). With disagreement, the linear readout is back near chance. Most of the loss happened even when the copies agreed.

A gap of 3° between two encoders is small, so we ran all of this again with `--seed 1`, which draws new pictures and new networks. The gap came back, 3° both times. Shape is less settled: in three runs the third encoder came out 1, 3 and 5.5 points behind the one with hue changes, and the interval excluded zero only in the last. So we claim the hue gap and leave the size of the shape gap open.

</details>

**Back to your third prediction.** The loss was ten times lower. Was the encoder better?

<details>
<summary>What you should see, and how to read it</summary>

![The loss, the spread of the codes, and the codes themselves, for three kinds of target](figures/w50_collapse.png)

| Target | Loss (median) | Spread (std) | Spread after rescaling | Effective rank | Shape | Hue error |
|---|---:|---:|---:|---:|---:|---:|
| Slow average of the encoder (EMA) | 0.0009 | 0.152 | 0.113 | 1.8 | 26% | 18° |
| Current encoder, gradient stopped (frozen copy) | 0.0002 | 0.009 | 0.012 | 4.6 | 33% | 28° |
| Current encoder, learns too | 0.0001 | 0.011 | 0.007 | 11.1 | 26% | 52° |

In the right panel, the two encoders without a slow average are the dot in the middle. That alone proves nothing, because the loss first rescales each code, so that its own 16 numbers have mean 0 and variance 1. That could blow the dot up again. So look at the spread after rescaling: 0.012 and 0.007, against 0.113 with the slow average. (An untrained encoder has 0.45. So the slow-average one has lost spread too, but only for a while: trained four times longer, with `--steps 3200 --seeds 4`, it climbs to 0.59 and the frozen copy stays at 0.01, in four networks each.) Without the slow average, nearly every picture gets the same code, and a code that never changes is easy to predict. Stopping the gradient alone doesn't prevent it here, so the slow average matters.

Here is the trap. Effective rank is supposed to detect collapse, and it scores the third encoder 11 out of 16, the highest of all. The measure ignores scale, so it reports how the tiny leftover wobble is spread. Print the standard deviation next to it.

And the wobble isn't empty. Our readout rescales every number first, so it still gets something out of a collapsed code: from the second encoder it reads shape better than from the slow-average one (33% against 26%). "Collapsed" and "useless to a linear probe" are different claims. None of the three gets far beyond an untrained encoder on shape (27%).

</details>

**Does this hold for real encoders?** DINOv2 was trained with random colour changes, CLIP wasn't. We gave both of them, and SigLIP, the same pictures and the same exam, using all the numbers in each code. **Make a prediction first:** is DINOv2's hue error near the 88° of our toy encoder trained with hue changes, or near the 6° of the other one? Then run it:

```bash
# downloads up to 1.5 GB, then a minute
python -m research_track.blocks.B10.w50_objectives --real
```

<details>
<summary>Check your forecast</summary>

It's 6°, against 3° for CLIP, so DINOv2 certainly kept colour. All three read shape perfectly. A rule that holds for 16 numbers and one kind of picture needn't hold for 384 numbers and millions of photos. There's a second difference. DINOv2's training turned the hue by [at most a tenth of the circle](https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/augmentations.py) each way, ours by anything up to a full circle. The last exercise below tests how much that matters in the small world.

Then we kept the readouts and tried them on new pictures with bright backgrounds, which they had never seen. DINOv2's hue error jumps to 55° while CLIP's rises to 10°. That says the readout didn't carry over, not that DINOv2 forgot colour. And averaging the pixels to a single colour beats all three on hue (2° on the old backgrounds, 5° on the bright ones), which tells you how easy this hue task is.

</details>

**Try it yourself.** Linear CKA is a common score for how alike two sets of codes are. It asks whether the same pictures lie close together in both, and 1 means the same up to rotation and scale. Take two pairs: the contrastive encoders with and without hue changes, and the pixel-rebuilding encoder against itself with stretched axes. For which pair is CKA higher? And which pair gives the same shape answer more often? Write it down, then run the study again with `--cka`.

<details>
<summary>Check your forecast</summary>

CKA hardly tells them apart, about 0.6 for both. The answers do: the first pair agrees on the shape 26% of the time, the second 100%. If you care about what can be read from a code, compare what is read.

</details>

**One more, and it's worth the wait.** Can one contrastive encoder keep both, shape and hue? In `augment`, change only the `if hue_jitter:` branch. Forecast shape and hue for a half-circle range and a fifth-circle range. For a fifth, draw `u` with the existing `torch.rand(...)` call and use `turn = 2 * math.pi * 0.2 * (u - 0.5)`. This gives a tenth of a turn each way, the size of DINOv2’s hue range.

<details>
<summary>Check your forecast</summary>

| Width of the hue range | Shape | Hue error |
|---|---:|---:|
| Nothing | 22% | 6° |
| A fifth of the circle | 38% | 5° |
| Half the circle | 74% | 85° |
| The full circle | 72% | 89° |

(This is a run of its own, so its first and last rows differ a little from the table above.) It tips over. At half a circle the linear readout is nearly back to guessing the hue. With a fifth it keeps the hue, and it reads shape better than without any changes. After such a small turn a red shape is still reddish, so hue still rules out most of the other pictures, but no longer all of them. Our guess is that the encoder then needs both. How would you test that?

So "trained with colour changes" says little until you know how large they were. DINOv2's 6° fits the second row, though a toy can't prove that this is the reason. Where between a fifth and a half does it tip? That's one number in one line, and we haven't looked.

</details>

**What this doesn't show.** These are 8 networks per objective, one small architecture and one renderer, and we didn't tune the predictive objective, so this is no ranking of methods. "Can't read hue" means a linear readout can't. None of the toy encoders reads shape much above chance on bright backgrounds, so what they learned is narrow. CLIP, SigLIP and DINOv2 are one model each and differ in much more than colour changes.
