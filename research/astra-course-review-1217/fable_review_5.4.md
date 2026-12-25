# 5.4 Mamba-2 and State-Space Duality: review

Worktree `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-433` (4dfe108f), nothing edited, CPU only. "page" is `chapter5_modern_architectures/instructions/pages/04_[5.4]_Mamba-2_and_State-Space_Duality.md` there. Scripts and logs: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l54/` (`notes.md` is the index).

## 1. Score: 8.5 / 10

The closest extension lesson to 1.2. The opener poses three rival outcomes and no result. The first surprise is Exercise 2, on the real model; the tool comes after the puzzle. Against: eight build exercises (up to three hours) separate the echo (page:360) from the next model result (page:1264); Part 5's verdict overclaims; "by content" is never tested. On 5.3: Exercise 9 repeats its one-token cache, and the step-size story (page:2015, Q4) never links to 5.3's Δ results.

## 2. Signature figure

Not in ten seconds. The stripe reads at once, but two of the middle panel's three curves are true by construction (page:1508 says so), and the bars need five tick labels read to find the one pair that flips. The result is a real woah; the figure undersells it.

A stronger one, from the lesson's functions: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l54/alt_signature.png`. Panel 2: shuffle the second half and the stripe breaks into dots that land on "the token after my earlier self" for 97% of readers (layer 6, head 21; the lesson's head: 33%). Panel 3: move the keys by -1, 0, +1, +2 and candidate 0, 1, 2, 3 wins, on three seeds. The -1 row is partly a self-match.

## 3. Findings, most serious first

1. **Part 5, "crowding, not forgetting"** (page:2130-2133, 2149). The "doesn't fade" cell also keeps 320 filler writes at full strength, so it doesn't isolate forgetting. Undoing the fade for the first copy's entries only: -1.44 to -0.36, -1.62 to -0.57, -1.15 to -0.22 (three seeds), against -0.17, -0.23, -0.10 for "doesn't write". Either arm rescues copying: a ratio, not a verdict. The lesson's four cells reproduce. *Ran.*
2. **"Lookup by content"** (page:2145) rests on two periods, which excludes only a fixed delay. With a permuted second half, the successor of the earlier occurrence gets -3.76 (top guess 55%) and the token that actually follows -12.0; the match is 2.9 to 5.2 SD at the content target and about 0 at 39 back, in all seven layers. True, but unshown. *Ran.*
3. **By construction, listed as falsifiable.** page:2146 names "a response that survives the cut" as the refutation; page:1509 says it had to be zero. *Read.*
4. **Knock-out control** (page:1585) removes entries 13 times smaller than the stripe. Pointing the stripe's coefficients three columns aside costs -2.11 (removal: -1.97); removing each reader's largest other entry costs 0.00. The claim holds. *Ran.*
5. **Seeds.** Key shift (+3.75 to +4.20), echo and knock-outs hold on three; the detector's list on 4 of 5, layer 19 is borderline. *Ran.*
6. **Giveaway.** page:1578 shows layer 4's knock-out before page:1636 asks which layer matters most. *Read.*
7. **Tests.** The repo's suite passes (141). Of 32 further mutants, three wrong ones pass, all minor (tests.py:86); a wrong `dt` is blamed on `read_out` (tests.py:322-324); `plot_evidence` rejects horizontal bars (tests.py:541-546). *Ran.*

## 4. Quiz

Keys hold on three seeds, clear of every edge. The best constant letter earns 4 of 12 interval points. Q1, Q2 and Q5 can be derived; Q3 needs content lookup, which the page only asserts. **Q4:** the Reveal's own model ("read from the first copy") predicts the two-copy collapse the lesson printed, -12.6, which is interval a. The key is b (-10.1 to -10.5), because the second copy still gives about 2.4 nats. Its explanation, marked untested at page:2375, mostly holds: give the second copy the first copy's step size and the cut leaves -3.81, not -10.10.

## 5. Recommendation: merge after named fixes

**Required**
- Reword Part 5's verdict and table row; ideally add the un-fade row.
- Q4: move the edges, so the Reveal's model lands in the key.
- Claims table, page:2145-2146.

**Optional**
- The permuted-half test and the new figure.
- The stronger knock-out control, and the step-size run in Q4's Reveal.
- Exercise 9 optional, with a link to 5.3's Δ.
- Move the prediction at page:1636 above the layer-4 look; fix the test messages.

Not done: a whole-notebook run; 1.1 read by outline only.
