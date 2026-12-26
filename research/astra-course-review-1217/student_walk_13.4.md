# Student walk of 13.4 (Opus 5.6 xhigh, b5b5011a)

**13.4 student walk, finished 08:57**

Page = `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/walk-412/chapter13_image_generation_interpretability/instructions/pages/04_[13.4]_Sparse_Autoencoders_for_Diffusion_Models.md` (generated, so fix the master). Tests = `exercises/part4_diffusion_saes/tests.py` in the same chapter.

**Ran:** all 10 coding exercises, each passed on the first try (CPU, toy tests), plus about 20 right and wrong variants. Figures and numbers come from the saved outputs. I did not measure my own cheat, because that needs CLIP.

**Blockers**
1. [test] tests.py:348: `test_my_cheat` rejects correct cheats. It uses 32x32 pictures, but the lesson's `paste`/`HALF` assume 512. The lesson's own blur, green noise and word TREE all fail, with misleading errors. Fix: 512x512 pictures, slices at 256. I tried it: blur, word and my own cheat pass.
2. [test] tests.py:329: the failure message reads `out['localised']['random']`, so a wrong control gives `KeyError: 'random'`. Fix: `['control']`.
3. [text] Page:2104: "fires in 41 of the 160 pictures, and most of those read as animals" is false. Only 16 of those 160 show an animal, and the scatter has about 25 low dots. Fix: "but only 16 of those read as animals".

**Confusions**
- [text, or code] Page:1784-1799: scores 2 and 3 report 5 and 9 trees "on the other side", unexplained. Probable cause (inferred, not rerun): `score_verdicts` compares halves, so a cheat that *lowers* its half counts as a tree opposite. One sentence would do; changing the rule changes results.
- [text] Page:1330: random is called the "easy opponent", yet the tree brush gains less against it (+3.06) than against the market (+4.17). The market brush lowers the tree score by 0.9. Say so near 1536.
- [text] Page:2203: "never on the animal", yet the squares sit on the dogs' chests. Say "never on the head".
- [text] Page:238: I couldn't see the street's "wedge" of sky. The map mostly shows one colour per picture, so lead with that.
- [test] tests.py:168: returning 0 or `None` for a silent feature passes; the spec says -1.

**Spoilers**
- The exercises notebook shows every figure uncollapsed, right under its "Make a prediction first". This is the AUTHORING.md standard, so it's a repo-wide decision.
- [code, results unchanged] Page:1769: the example blind-test letters sit just below the sheet. Move them to `utils`.
- [text] Page:1549: the rectangle beats the brush, but no option says "more".
- [text] Page:78 and 894: "a cheat that beats your own score" answers the later prediction.
- [text] Page:1237: "nothing to do with trees" hints at B.
- Half the blind sheet (rectangle, noise, word) is recognisable at a glance, so it is blind only for the other 15.

**Best moment:** a blank rectangle outscoring real trees (+4.70 against +4.17), then the word TREE beating every repair. Two other results surprised me: 24% of random directions earn a name (I guessed 2%), and random features raise P(woman) almost as much as the chosen ones.

**Weakest stretch:** Part 2, where the learner writes no code. "Design the experiment" (4 dots, 25-35 min) is fully specified, so nothing is left to design.

**Quiz:** no valid score. My source dump included the key before I answered. Reasoning from the lesson only, I'd give c, c, C<B<A, b, e = 9/13 (Q2 wrong, Q3 partial).
- Q1, Q2 and Q5 need no lesson: the baseline box gives them. The midpoints of k=8 and k=32 are 0.79 and 2,785 (true: 0.795 and 2,725), and 2 x 0.36 = 0.72. Q2 is rated Hard.
- [text] Q2's Reveal says nothing to someone who chose c.

**Against the official solutions:** mine are equivalent. The only correct solutions rejected were the `paste` cheats; the only wrong ones accepted were the -1 case.

Nothing in the worktree was changed. Notes: `/tmp/claude-1000/s/957641413052/scratchpad/walks/l134`
