# Forty research questions to keep after the course

Use **Review → Landmark papers** in [STUDY.html](../../STUDY.html) to keep a small personal queue. The original course runs on study weeks. This optional set runs on the clock of the device you are using. The 40 selections emphasize ideas that recur across different research decisions, including a few recent papers and tooling reports worth challenging. They are an editorial choice. They are neither a citation ranking nor a list of claims to accept.

**First sitting, about 12 minutes.** Pick the original question you find most interesting. Try one mechanism and one application, for instance S07 on induction heads and R01 on single-direction refusal. Open the source and find the specified passage or diagram. Close it. Give one result you expect on an unobserved case and your reason. Press **Add to queue**. Answer one card at a time. If you have not studied this source yet, pause it and read the guide before your next attempt.

| On-time return | What to do without notes | Pass only if |
|---|---|---|
| Day 1 | Reconstruct the idea and make a prediction | You identify the causal or statistical question and the condition that makes the prediction work. |
| Day 7 | Solve a small instance | Your sign, scale and denominator are correct, and you know what idealization you used. |
| Day 30 | Challenge the inference | You give a rival mechanism that can match the observation and a test distinguishing it. |
| Day 90 | Transfer the lesson | You adapt the measurement or intervention to another setting and identify an actual failure condition. |
| Day 180 and beyond | Cycle the four tasks every 90 days | Change one number or assumption before answering a familiar question. Reusing the same wording earns no special credit. |

Intervals are a study convention. The desk adds 6, 23 and 60 days to the time of each of the first three passes, then 90 days after every later pass. A **retry** preserves your current task and delays it by 24 hours. **Pause** retains mastery and due date, so resuming an overdue paper makes it immediately eligible. Reopening Review refreshes the queue. The schedule adjusts to actual study time. No background process, remote account or notification is required. Only enrollment, counters and due times are retained here. Copy any insight into Notebook before grading. Export progress to keep a backup.

## How to choose the next two

- [Mechanisms and features](Mechanisms.csv) joins the transformer circuits program to causal testing, superposition, dictionaries, model editing and natural language autoencoders. Test one measurable prediction for a circuit and an alternative implementation of the same behavior.
- [Perception and generation](Perception.csv) connects ViT, CLIP, BLIP-2, visual instruction tuning, Winoground, wav2vec 2.0 and three ways of thinking about diffusion dynamics plus latent diffusion. Compare the exposed representation with the downstream score.
- [Adversarial change and calibration](Shift.csv) crosses robust optimization, shortcuts, transfer, attack evaluation, rubric disagreements and preference learning. Keep input disturbances, inference procedures, training changes and evaluator access distinct.
- [Bias, refusal and service](Service.csv) links gender and racialized error, representation in image generation and assessment of unwanted exposure to refusal, harmfulness, geometry, Heretic, Spellbreaker and reasoning. Separate what the user receives, what the judge reports and what a mechanistic intervention changes.

An applied four-paper start uses S29, S53, S01 and R01. Before each return, ask what would go wrong if an object, a person, a class and a request shared one denominator. Reuse an existing review if it covers the same skill and add another landmark only when you can identify a new comparison it buys.

## Import the deck

**Use one method for each set of cards.** Open [ARENA-Studio.apkg](ARENA-Studio.apkg) in Anki and choose Import. It contains two subdecks, **Landmarks** with 160 cards and **Visual SAE** with another 16. Anki supplies its own scheduler. The day tags identify the intended review task in Studio. They do not set due dates in Anki.

The package was imported and imported again with Anki’s 26.11 Python backend in an empty temporary collection. The second import matched the same 176 notes. The older TSVs do not carry the same note identifiers. If you have already imported them, importing the package can duplicate material. Keep your existing history. No daily activity or review history is bundled.

Four cards refer to a local chapter, [Reasoning](../Refusal/Provenance/Reasoning.md). Keep the course available when reading them. To rebuild with Python 3.12, install `genanki==0.13.1` separately and use [build_anki.py](build_anki.py). The optional [test](verify_anki.py) needs `anki==26.11`. It uses a fresh temporary collection. Neither package is required for the study desk or notebooks.

## Optional TSV import

[Anki.tsv](Anki.tsv) contains all 160 independent prompts, worked responses, source locations and tags. Use a private local profile and a new deck. In Anki Desktop import as tab-separated UTF-8 text with HTML enabled, first field front, second back and third tags. Inspect the preview for three fields and 160 notes using the Basic note type with one card per note. The header lines are file directives. The codes are shared with the main reader. Some source links lead to online papers, others give a local chapter path for the full reading. See the [Anki text-import manual](https://docs.ankiweb.net/importing/text-files.html).

Anki supplies its own scheduler. Importing the complete file makes the four tasks independent cards. If using this version, suspend transfer tasks until you can reconstruct the argument, or build a filtered deck from the tags. No browser progress or grading sync is included. The reader and Anki export are two ways to study the same 160 prompts.
