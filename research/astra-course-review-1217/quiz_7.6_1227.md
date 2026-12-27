# Fresh quiz taker for 7.6, 27 Dec, commit 00f20275e

**7.6 quiz: 4/11 before the lesson, 9/11 after.** I wrote both rounds down before opening the key. I read text and code only, not the figure images.

| Q | before | after | key |
|---|---|---|---|
| 1 | c | c | c |
| 2 | b | a | a |
| 3 | c | c | **b** |
| 4 | c | e | e |
| 5 | d | d | d |

**Q3 miss (55%):** partly fair. The lesson supports "more than 28%", but not how much more. The reveal addresses only d/e, not c.

**(a)** Clear, and the race text matches its table (3.22 against 3.33). One gap: "reacting to it hardly" (cell 89) holds for the told reader. Blind, the controller (0.318) loses to all-no (0.250) and beats all-yes (0.364); cell 99 never mentions the plans.

**(b)** Yes:
- Cell 128 prints "new sentences per latent" and titles the figure "blue new", but copied excerpts count as new. Cell 62 defines repeated as "the answer was already in the prompt". Only the help in cell 129 corrects this.
- Cell 85, "The test sentences come from new excerpts": *braska* and *Alabama* were in the probe grid; *river* and *because* are unrelated words.

**Other sentences**
- Cell 115, "we can't tell experiments and excerpts apart": random edits are clearly worse on the edit score (-0.078 [-0.139, -0.021]).
- Cell 100, "37% of the sentences are unrelated": the blind errors imply about 40% (at 37% the controller gets 0.329, not 0.318). Probably pooled versus per-latent averaging; not checked.
- Q4 reveal, "expect anything from new words": "any context" helps only with new contexts.
- Cell 107, "tiny lead of 0.007": the table gives 0.008 (rounding).

**Giveaways:** none.

Answers: `/home/bitwise/.cache/arena-lessons/scratch/walk_76b_1227/answers.md`
