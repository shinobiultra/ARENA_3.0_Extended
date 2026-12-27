# Second student walk through 15.1, 27 Dec, commit b95bd27cf

**15.1 short walk, done 21:26.** Master = `infrastructure/chapters/chapter15_peft_misalignment/master_15_1.py`; fixes need carrying to the page and notebooks.

**Blocker (test fix)**
- `exercises/part1_lora_dora/tests.py:530`: `test_mute` reads `layer.r` and `layer.alpha`. The exercise never asks for them. My `LoRALinear` passed its own test, then correct `mute` code died with `no attribute 'r'`. Fix: use `layer.lora_A.shape[0]`, and add at master:392 "store them as `self.base` and `self.alpha`" (master:1272 needs both; `test_lora_linear` needs `.base`).

**Text fixes**
- master:2103: the title says "find a review", but the task is an intervention on the adapter, and the answer warns against editing the review. Retitle: "design a test that 'it reads *not*' could fail".
- master:2669: quiz Q4's diff uses `whole_w0`, which exists only inside the solution. Use `pretrained[n]`.
- master:2422: "about as often as chance" fits 4.3%, but the new-words column says 9.0%. Add a clause, probably that some new negators span several tokens (I didn't check).

**Numbers:** I found no other mismatch between text and saved outputs in parts 1–5 and the quiz reveals.

**Story:** a discovery, not a contradiction. The lookup rule's 1.0 and 0.0 make clear why unfamiliar words matter. Best moment: the constant vector, then the last check removing its lead. Two gaps:
- What LoRA is good for appears only in part 2 (master:1080). Repeat it at master:2535, with why a constant was enough here: the frozen model already ordered every pair correctly.
- master:709 promises new words "whenever we can", but the `mute` table (master:2209) omits them. Optional; adding them changes a cell and its output.

**Spoilers:** mild. The objectives (master:147) announce the constant vector.

**Quiz:** 8/14 before, 7/14 after. I gained Q4, lost Q2 and a point on Q3, and missed Q5 twice.

**Exercises:** `LoRALinear`, `truncation_curves` and `mute` pass (`mute` only after I added `.r`). All 13 wrong or renamed variants were rejected, mostly with helpful messages. The lookup rule and constant vector have no exercise, only given code and predictions. I skipped the other exercises and ran no real model. Nothing was declined.

**Merge after text or test fixes.**
