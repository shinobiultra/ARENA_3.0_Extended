Line numbers are in `infrastructure/chapters/chapter8_automated_circuits/master_8_7.py`. "Ran" means the 1732 prompt on CPU; the lesson's numbers and quiz keys reproduced.

## 1. Score
7/10 against original ARENA. The puzzle is real, the numbers hold, the tests are strong. But the best result sits in a quiz reveal, and the learner watches the climax.

## 2. Main figure
Not in ten seconds. The signature scatter needs three terms decoded, and its colours draw the layer-0 story that Q6 retracts. The same data holds a stronger one: GPT-2's effect ÷ prediction by layer, a staircase from 0.05 to above 1. Rendered: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l87b/fig_by_layer.png`.

## 3. Findings
1. **"Without layer 0" rests on two supernodes** (ran; 1764, 2318, 2408). After dropping layer 0, layers 8 and 9 hold 63% of the prediction variance. Without them too, r is 0.33 with nothing frozen (lesson: 0.77) and 0.68 with both frozen (0.89). The lesson makes the mistake it teaches at 1658.
2. **"Splits cleanly" is one order of six** (ran; 2243, 2412, 76): see (c).
3. **The put-back uses one order and one source** (ran; 2067, 2109): see (a).
4. **The climax is given** (read; from 1860): after the five-minute `leave_one_layer_out`, the learner writes no more code.
5. **Part 1 barely connects** (read; 206): edge-gate IG returns only in Q1.
6. **No path without CUDA** (ran; 197), though a graph took six minutes on two CPU threads.

## 4. Answers
**(a)** Half. "No single MLP" holds: one real MLP alone leaves 0.67 to 1.27 of the slope (0.57 to 1.34 across all eleven prompts). Layer shares are pure order: MLPs 6 to 11 take 0.09 in the lesson's order, 0.67 from the top. "Distance, not layer 0" isn't shown, because every column has the same source. The surviving rival: layer-0 features write something special. Cheapest test: enter one fixed write at each layer, three forward passes. For `32`'s write, GPT-2 ÷ replacement is 0.10 at layer 0, 0.22 at 2, 0.59 at 4 and 0.90 at 6. The layer-8 write scores 1.39 at home and 0.11 at layer 0. So distance wins on all five greater-than prompts and on London, Moscow and Beijing. Tokyo is weak (0.33 to 0.54); Paris (flat near 0.2) and Berlin don't fit.

**(b)** No. Slopes for layers 0 to 6: 0.05, 0.02, 0.23, 0.05, 0.36, 0.77, 0.47; for layers 8 to 11: 1.0 to 1.4. Layers 0 to 4 hold 58 of 83 supernodes. Layer 0 is a fair first suspect and an unfair summary: the correction exists only at 2700.

**(c)** Yes. Other orders give floor 2.2, attention with LayerNorm 1.4, MLPs 4.8; or MLPs 9.9, floor 0.8, the rest 1.8. Freeing LayerNorm alone in the replacement model takes −2.31 to −0.18, a factor of 12.9. Only the replacement model has a floor: frozen GPT-2 is nearly linear in dose. Robust: the MLPs are the largest factor, 3.7 to 9.9.

## 5. Tests
The oracle file passes (51 wrong variants fail). Two of my wrong ones pass: `matched_control` in any matching order (`tests.py:270`; harmless on the real graph) and `predicted_effect` propagating through pruned features (`tests.py:139`). One equivalent solution fails: `real_effect` using `run_transcoders` activations, not `graph.feat_act`.

## 6. Quiz
Keys clear the edges (nearest 0.07, Q1); Q6's tie has 0.04 to spare. Q1, Q3, Q4 and Q6 are derivable, Q5 weakly. Q2 isn't: 2117 warns against reading one layer's share off the chain, which supports c, d and e alike. One letter everywhere earns 3 of 14. "Same as the lesson's number" plus "D < C < B < A" earns 11 of 20.

## 7. Length and pace
About 135 minutes of exercises plus the quiz: fine, but Part 3 sags. Cut Part 1 to a warm-up, drop the four-worlds table, and move the control ladder after the main story.

## 8. Recommendation
Merge after fixes. Required: put the by-layer result and figure in Part 3 and its summary, rewording the "without layer 0" claims; show a second order beside "splits cleanly"; add the depth-of-entry cell or the reverse chain, and replace Q2. Optional: the put-back as an exercise with an `order` argument; a CPU path; a pruned-in-the-middle test.

Not run: Tokyo's graph. The eleven-prompt check uses all layer-0 features at the key token. The worktree's `.fable_l87b/` holds a 207 MB cached graph.
