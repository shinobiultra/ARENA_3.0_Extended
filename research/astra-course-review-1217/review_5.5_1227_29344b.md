# Astra 6.3 Ultra on 5.5, 2026-12-27, commit 29344b91b

**8.5/10 — DON'T MERGE until these small fixes land.** The corrected derivation, matched perturbations and ten-token discovery are excellent teaching, but the new swap analysis overstates its evidence.

### Must fix

1. **CODE — `master_5_5.py:2248–2262,2305–2309`**. The transplanted memory includes token 32, but the borrowed target uses donor depth through 31 plus the recipient’s token 32. This makes sense for delayed parity. For brackets, 84/210 targets disagree with actual donor depth, 41 start at −1, and **zero borrowed histories remain legal through step 16**. Plot paired disagreement with untouched predictions instead. At step 10, the rule actually gets 210/210 versus Mamba’s 33.8%.

2. **CODE — `master_5_5.py:1689–1705`**. The simpler selectors report changes on 64 search strings alongside intervention results on 512 evaluation strings. Evaluate all selectors on the latter. Report “>4” if no group meets the 5% criterion.

3. **TEXT/TEST — `master_5_5.py:2585,2681–2682`**. The 30.7% position-only baseline chooses answers using test labels. Label it an oracle. Fitting on training strings gives 28.6%.

### Otherwise

Points 1–2 and 5–6 pass. The perfect single-switch baseline correctly gives \(k/64\) random disagreement. All five quiz runs support the keys, minimum edge clearance .048, constant-letter score 25%. `one_channel.png` remains instantly convincing.

**Checked:** 19 focused CPU tests passed with plotting imports stubbed, including rejection of all four previous mistakes. Recomputed bracket and Q5 baselines. Read R9, original 1.2 ablation, revisions and saved outputs. Viewed all eleven figures. No edits, training, fresh kernel or preservation audit.