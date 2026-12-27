# Astra 6.3 Ultra on 5.7, 2026-12-27, commit 77be9e87a

**7.5/10 — Rework before merging.** The crossed replies and `crossing.png` deliver a genuine ARENA-style aha within minutes, but the experiment behind the bigger surprise still has a donor confound, and the lesson overstates what several controls establish.

## Must fix, most serious first

1. **CODE — `master_5_7.py:983–1001,1041`.** The entry sweep uses four cyclic language pairs repeated three times. Knowing the pasted language predicts the state's language perfectly by taking its predecessor. German always receives Spanish, contradicting the German/French example. Use all 12 ordered unequal pairs instead, at the same batch size. Cross both word orders with both wordings, keep donor codes matched between neutral and instructed lists, and include a mere mention of the language at the same position. Show unpatched and all-other-entry controls alongside the sweep. **Requires GPU rerun.**

2. **TEXT — `master_5_7.py:599–603,677–679,901–907,1944–1947`.** Yes, order is reversed. The 192/192 is genuine across both door orders, ruling out a simple first/last rule. It establishes conditional donor use. Exclusive storage remains untested. The neutral list defeats state sufficiency, while the list alone succeeds in 62% for one wording. Replace “have to agree” with the observed conditional pattern. Locker instruction-first already gives 23/24. The syllabus also requests an as-text control (`syllabus.yaml:142–144`), which is missing **[CODE]**.

3. **TEXT — `master_5_7.py:47–72,973–1043,1533,2101–2115`.** None of the four data-informed choices is disclosed where taught. Explain that the question, sweep, toy distances and Q5 emerged from exploration. Preserve the failed preset criterion explicitly. Locker's complement recovered 4/12, exceeding the permitted 3/12. The peak itself was selected on those same observations.

4. **TEXT — `master_5_7.py:559–567,601,832,985,1065,2294`; `utils.py:371–415`.** Explain pairing. NumPy seed 0 initializes both imaginary guesses and codes. Seeds 1–4 restart across wordings, as do quiz seeds 11/12 across questions. Three check codes recur from earlier experiments. Toy training resets seed 0 across architectures, with distinct draws per copy but joint gradient clipping. Evaluation seed 10000 is shared across copies, architectures and Q5 training seeds 1/2. These are paired comparisons. Avoid implying independent replications or attributing variation solely to initialization.

5. **TEST — `tests.py:74–105,109–131,193–196,262–268,332–351`.** Wrong implementations passed mocked assertions: nine separate reply calls, filtering unknown codes before checking uniqueness, hardcoding three donors, and omitting the shift control. Check call counts, mixed known/unknown codes, another batch size and exact training calls. Also reject detached gates (`grad is None` currently passes) and check BF16 numerical accuracy against the FP32-state oracle.

6. **CODE — `master_5_7.py:2115,2262–2267,2350`.** Q5's stable sort awards 6/6 even when all four accuracies tie because insertion order is the answer. State ε and verify with `Ranking.from_values`. The recorded ranks themselves are correct.

## Optional improvements

- **Baselines.** I scored 192/192 without a model using row identity and the list donor's last ten tokens. Even two language-marker words plus digits suffice. Perfect scores 100%, independent guesses 6.25%, whole-message copying 0% crossed. Toy random accuracy is 6.25%, versus exact expected mode baselines 16.60% and 28.79%.
- **Quiz.** Keys `a/e/NEITHER/c` and Q5 agree with both runs. Nearest interval margins are 0.10, 0.090 and 35.49 respectively. Constant letters earn 33.3%, passing. But `e/e/NEITHER/c` plus shorter-is-better earns 14/18. Make CLOSE versus TRAINED the central challenge.
- **TEXT — `master_5_7.py:1535–1536,1912–1949`.** B precedes 12, not 2. Don't reveal the ordering hypothesis before prediction or claim mechanistic necessity from accuracy. Keep the title. All three alternative operators receive substantive implementations and training.

**Checked** upstream 1.2's ablation exercise, learner notebook, master, page, tests, saved outputs and all six matching figures. Ran short CPU tokenizer, scoring, seed, baseline and mocked-test probes. No edits, GPU run, fresh kernel or preservation audit.