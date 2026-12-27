# Second student walk through 5.7, 27 Dec, commit 588454e7b

**5.7 short walk (done 21:25). No blockers.** `P` = `chapter5_modern_architectures/instructions/pages/07_[5.7]_Griffin_xLSTM_Hyena_and_Hybrid_Models.md` in the walk copy; edit the master.

**Text fixes, most important first**
1. P:846, 982, 1042: "both memories ask for *another* language" states Q1's answer. Part 2 never tested a list asking for English. Fix: "both ask for one of the four languages", then adjust the Q1 reveal (P:2011). Otherwise relabel Q1 from Hard to Easy.
2. P:1042: the summary says "usually" without the exception. Add: "in one wording of four, the list alone was enough in 67%".
3. P:904: "we paste one entry at a time" follows a prediction whose options include "one". Move it below the figure.
4. P:1410: "from the layers below it" gives away the below/above prediction (P:1720). Say "from its partner".
5. P:1815: stated as absolute, but Part 2 has 95 of 96. Add "nearly always".
6. P:978: doesn't mention the full stop's 8% in "locker, instruction first", which the figure shows.
7. P:1790: one sLSTM copy scores 0.47 on the easy list, never mentioned. Name it.
8. P:2245: suggests the "only mentions" control already run at P:982. Drop that sentence.
9. `utils.py:552`: purple and black dots in the quiz figure mean nothing. Use one colour.

**Numbers:** every sentence I could check agrees with its saved output, and all six PNGs match the notebook. No saved output backs the Q3 example reply (P:2037), the float32 check, the mLSTM without attention, the erased list, or the run time and memory.

**Headline:** true to the results. Before the model leaves English, both memories must usually carry the instruction; then the running state picks the language and the list gives the code. The exception is explained in the answer (P:846), not in the summary.

**Quiz:** 10/13 before (Q3 wrong: LANGUAGE), 13/13 after. The first score is flattered: your brief hinted at Q1, and a commit title mentioned Q2. Q5 was a low-confidence guess both times.

**Exercises:** `paste_entries`, `partner_table` and `slstm_memory` passed first try. All eight wrong versions were rejected, with useful messages. I didn't do the other exercises or run anything on a GPU.

**Best moment:** "the state only" gives 100% English; it's what corrected my Q3. **Weakest:** Q1, as worded now.

Merge after text or test fixes.
