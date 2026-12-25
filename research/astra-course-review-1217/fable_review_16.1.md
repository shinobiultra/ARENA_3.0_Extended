# Fable 5.2 (xhigh) review of 16.1 at 059872ae, 2026-12-25: 7.5/10, merge after three small fixes

Line numbers: M = master_16_1.py, T = the lesson's tests.py, both at 059872ae.

1. (run) Part 4 claims a saving that doesn't exist in model calls (M:2149, M:2165): the balanced six evaluate 14 of 16 states, the 12 even orders all 16.
2. (run) `test_is_balanced` (T:345) accepts "checks pairs only" and "sample size divisible by group size".
3. (run) `_check` (T:56) accepts lists; the next cell then fails on `.sum()` or `.item()`.
4. (run) The signature statistic is degenerate (M:1067, M:1126): with four negative and four positive effects, any nonzero number has the wrong sign in 4 of 8. The task text answers the control prediction (M:1061), and a hard-coded control passes. "Exactly right" contexts give 2, 0, 2 against 8, 8, 8.
5. (run) Q3 carries 6 of 16 points; copying the unchanged order scores 4/6, the targeted misconception 5/6.
6. (read) Two discoveries are told before the learner sees them (M:352, M:1905-1912).
7. (run, minor) signed dummy credit and first-against-last symmetry pass `test_axiom_violations` (T:231); `find_balanced_orderings` that ignores `max_tries` hangs the test (T:371).
8. (read, minor) Harsanyi dividends, Banzhaf value and antithetic sampling are never named; "control" has two meanings.

Length: 14.8k words against 18.8k-36.7k for originals 1.5.1, 1.2, 1.5.4 and 1.4.1. Suggested cut: about 600 words.

Checklist. Helped: item 4 most, then 1, 3, 6, 8, 9 and the "never behind utils" half of 7. Forced: the 25-line half of 7, and 5 outside Part 1. Item 2 is met vacuously by a toy.
Missing: outcomes fixed by construction don't count as controls; a toy shows or names the effect on a trained model; savings counted in model calls; quiz questions scored for lazy strategies; literature names for home-made terms. Item 1 contradicts AUTHORING.md's opener default.
