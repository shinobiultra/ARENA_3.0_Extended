# Student walk of 8.7 (Opus 5.6 xhigh, 8d294a22)

**8.7 walk: no blockers.** All 14 tested exercises (13 core plus bonus `minimality`) passed on my first try, on CPU with toys.

Line numbers are in `infrastructure/chapters/chapter8_automated_circuits/master_8_7.py`.

**Fix before merge (text only)**
1. **:545** "the series ends after at most 12 terms" is off by one. It is `m` plus 12, so 13. Following the text literally fails `test_node_influence`, and the error message doesn't point to the cause. Fix: "at most 13 terms: m, then one per layer".
2. **:2185** asks which step "will close most of the gap" for `32`. By subtraction it's the floor (4.64→2.32, against 2.31→0.63 for the MLPs). The help and summary answer in factors and name the MLPs, so a correct learner thinks they're wrong. Fix: "which step shrinks the effect by the largest factor".
3. **:974** says `run_transcoders` "returns a cache". It returns `(cache, acts, errors)`.
4. **:1724** The reference plot silently clips ratios to [−1.1, 2.1] (:1754), but the instructions don't say so. My unclipped version, on synthetic data, ran from −6.7 to 4.9. Fix: add the clipping to the bullet.

**Confusions**
- **:1576** `32`'s prediction changes from −4.64 to −5.13 because the graph is now unpruned. The reason only comes much later. Text fix.
- **:746** prints two identical `layer 0, ' 17'` rows. Adding the position changes a code cell and its saved output.
- **:2309** "2 × 3.7 × 1.8" comes from a collapsed help, so it means nothing if you skipped that. Text fix.

**Spoilers**
- **:1727 and :1796** "Draw it yourself… compare it with ours when you're done", but our figure is already pre-filled under the exercise cell. Fix: move it into the solution dropdown. This changes the build tag, not results.
- Nine "Make a prediction first" prompts also sit above a visible saved figure. `AUTHORING.md:200` prescribes this, so it's your call.
- The objectives give away that shares depend on order (:137).
- Q5's stem gives both ends (about 1 and 0.53), so interpolation gives the answer.

**Best moment:** the layer-8 write that GPT-2 honours at 1.39 drops to 0.11 when it enters at layer 0. The equal-push control also surprised me: I guessed 2–5× would be left, and it's 1.5× [0.9, 2.4], winning 51% of pairs.

**Weakest stretch:** the correlation section after `leave_one_layer_out`. Two more printed tables of r repeat its moral, with nothing to write.

**Quiz: no valid score.** I dumped the whole notebook at once and saw the key before answering. My reasoning reproduces all six answers, but that isn't evidence of difficulty. Q1, Q3 and Q5 look answerable from the question, the toy graph or the architecture alone. Q2 is the 1.41 already printed in the lesson's table.

**Tests are sound:** they rejected all 60 genuinely wrong variants I tried and accepted three correct alternatives. Two more variants I had labelled wrong were accepted, but they are mathematically equivalent. My solutions match the official ones in substance.

**Not done**
- No GPU cells; I used the saved outputs.
- I didn't write my own answer to the no-code exercise "what could make early layers worse?" before opening the hints.
- I skipped the "Try it yourself" cells.
- Because I read the page through first, some of my predictions were already spoiled. My speed says nothing about pacing.

The worktree is clean. Scripts and notes are in `/tmp/claude-1000/s/957641413052/scratchpad/walks/l87`.
