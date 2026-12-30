# 09 · The overnight archive

**Oral exam · 12 minutes · no notes.** All quantities are invented population moments. You have a marker, a board and one request for data.

A radio observatory records two signal channels $X=(X_1,X_2)$ before a filter and $Y=(Y_1,Y_2)$ after it. Half the records come from each shift. Across the archive, the input mean is $(8,6)$ and the output mean is $(4.5,3.25)$.

- The early shift's input mean is $(8+d,6+d)$ and the late shift's is $(8-d,6-d)$. The signals are signed. The only known restriction is $d\ge 0$.
- Both shifts have input variances 5 and 5, with covariance −3.
- The archive subtracts the overall **input** mean, then keeps the one unit direction of greatest variance. Its recorded direction is parallel to $(1,1)$, with no tie.

Two engineers offer competing specifications.

- **Clock.** The filter multiplies both channels by ½ early and by ¾ late.
- **Band.** The filter multiplies each channel by its own positive constant, unchanged across shifts.

Assume exact multiplication without offsets. The director says the filter must favor one channel and that the archive has found the strongest fluctuation within a shift.

## Your defense

1. **Minutes 0–3.** Commit to a verdict on each claim. Fit or exclude each specification using every fact supplied. If both fit, try to make them agree on the **entire distribution of inputs**.
2. **Minutes 3–6.** Under Clock, the observatory rebuilds the input archive with an early share of 1/20, then 1/21. Nothing else changes. Predict the stored direction each time. Does this experiment identify the filter?
3. **Minutes 6–10.** The archivist can return either the early mean of $Y_1$ or the early mean of $Y_1-Y_2$. Choose before requesting it. Show why the other receipt can mislead. The office may perturb the returned scalar by at most 0.14 in either direction. Will your choice always separate the specifications? What about 0.15? Allow each engineer to use any $d$ consistent with the original archive.
4. **Minutes 10–12.** Deliver a 60-second ruling, including one observation that would make you reject both specifications. Say what must stay paired and what you would resample if these were estimated moments.

Lock your written verdict before opening [the chair's ruling](10-Ruling.md).
