## Three changes before building

1. **Make the figure show joint success.** Pilot L245, `counts.argmax(-1)`, plots two independent modes. Six replies could speak German with assorted wrong codes, six could give the French code in assorted other languages. Beautiful stripes, **zero correct combinations**. Annotate each cell with the joint success rate already computed at L224. Perfect is 100%. Independent uniform guesses among four donors give 25% per attribute and 6.25% jointly. Randomly copying either intact donor gives 0% jointly off-diagonal.

2. **Break the position confound.** L77 always puts language first and code last. A mechanism preserving early instructions and copying recent numbers produces exactly the predicted picture. Reverse clause order, rotate codes across languages and plot both pasted-text orders on the same axes. Crossing is genuinely empirical, but establishes which intervention controls behaviour, not where information is exclusively stored. The existing master L1272 already explains why the memories can contain each other's information.

3. **Make the learner discover the contradiction.** Immediately after their first crossed reply, ask them to predict which language the model will *say it was instructed to speak*. Then request the language name and door code in one complete sentence. A German sentence claiming it was instructed to speak French would be extraordinary. L79–80 currently uses separate replies. Hide the prediction in plan L33 and published results until afterwards. Move the 65-minute implementation detour behind this discovery.

## Remaining problems

- **Controls.** Pasting doubles length and changes recency. Counterbalance order and add length-matched filler. A weak diagonal could reflect poor multilingual instruction-following. Same-language/different-code needs reciprocal same-code/different-language donors with matched token positions and frequencies. Zeroing destroys scale, channel shuffling destroys learned alignment. Add an unrelated intact state matched for length and norm. The pilot implements neither pasted text, same-language swaps nor shuffling.

- **Scoring.** L212 `str(codes[s, d]) in text` accepts multiple codes and substrings. L240 silently awards the last matching donor. Require exactly one standalone code. L86 counts repeated vocabulary hits as language evidence. Blind-check actual replies, including failures.

- **Cache validity.** L182 overwrites `queries` every iteration. L198 reconstructs the reference from the same split tokens. Assert equivalence to independently tokenised complete chats. L200 checks only `item == 0`. Verify every diagonal and each swapped state tensor.

- **Replication.** Twelve code sets, one template, fixed languages. Bootstrap whole sets, reserve fresh templates and codes after model selection. L386 uses two seeds versus three promised.

- **Toys.** L333's width-four convolution can bind adjacent pairs without recurrence. Keep shift, add convolution-only, actually pilot the distant-header task. Chance is 1/16.

- **Fallback.** L284 `asked = people[who[-1]]` makes copying the last animal perfect. Randomise the queried fact and match distances across windows.

**Likeliest disappointment:** Griffin copies codes but language follows attention or defaults to English. Teach redundant storage and intervention-dependent access, with the failed dissociation visible.

Read-only review. No trial results inspected or tests run.