# Fable's short last look at 14.4, 27 Dec, commit f63267b39

**Merge after these fixes.** All quoted numbers match the saved outputs; Q3's "B = C" is fair.

Paths: `infrastructure/chapters/chapter14_jepa_world_models/master_14_4.py`.

**Text fixes**
1. :1125 "compare down the table's columns" is wrong: in the saved table the groups are columns, so only the training differs along a *row*.
2. :2810-2811 the snippet uses `torch.rand`/`torch.where`; the lesson only has `import torch as t` (NameError; read, not run).
3. :2657, :2786 Q5 divides by the fast clips' variance (~101, ordinary 8.3). With the ordinary variance the same reading is ~1.9, interval e. Say which.
4. :2593, :2752 Q2's interval c holds both the baseline 0.007 and the result 0.016, so "nothing changes" wins without the lesson, and "a or b = costs nothing" is wrong. Edges 0.004/0.01/0.05/0.3 keep key c.
5. :1130 "the quiz asks about one that cannot" gives Q2 away; delete.
6. :2749 "no reason to carry it": the third frequency is read at 0.061 (untrained 0.046). Only its phase is unpredictable.
7. :2758 Q3 never says 0.1 was chosen after the pilot. Add it: any width from 0.03 to 0.26 gives the same key; B is 0.02 below C in both seeds, while the same seed-0 call gave 0.683 in Part 3 and 0.694 here.

**Code-cell fixes**
- :2417 `fillna("-")` on floats: saved output carries a Pandas4Warning and "0.0" beside "0.000"; cast to object first.
- :2906 `EDGES["Q2"]`, if fix 4 is adopted.

**Optional**
- :1502 no sentence mentions the flow figure.
- Q3: putting A last earns 2 of 3 points unaided.
- Q2 has no phase-coherent twin.

Ran: `test_column_velocities` against six wrong variants (sign flip, copied column rejected). Everything else read only.
