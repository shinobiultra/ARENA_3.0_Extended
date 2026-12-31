# Which repair survives an ink control?

**15 minutes after [01 · Block](01-Block.ipynb).** Use the same eight scenes and the same cut. A repair replaces a component of the wrong-word computation with the corresponding component from another image. The blank donor removes both the letters and the ink. The scrambled donor permutes pixels inside each of the seven band patches. It preserves each patch’s colors and ink quantity while changing their arrangement.

You have measured gains of +8.66 for a blank key repair and +8.78 for a blank value repair. Predict what happens when the replacement keys come from scrambled ink. Will the answer depend on the source of the values? Pick a maximum error you would tolerate in a claim that the key effect is constant.

## Measure all nine cells

Keep the query and residual at the wrong word. Independently choose the entire key bank and the entire value bank from the wrong, blank or scrambled image of the **same scene**. These are contextual vectors after eleven blocks. Gain is the true-minus-foil change from the original wrong-word score, averaged over templates and then scenes. Use your functions in the 01 kernel.

```python
def gain(i,j):
    heads,_ = attend(q[1], k[i], v[j])
    return margin(finish(heads, r[1])) - margin(Z[1])

order = [1,0,2]
by_scene = torch.stack([torch.stack([gain(i,j) for j in order]) for i in order])
table = by_scene.mean(-1)
print(table)
print('How many key changes lowered the score?', (by_scene[2] < by_scene[1]).sum(-1))
```

Before inspecting the table, complete the sentence “Moving the keys from blank to scrambled changes the gain by ___ logits **when the values are ___**.”

<details><summary>Inspect all nine measurements</summary>

| Keys ↓ / Values → | Wrong | Blank | Scrambled |
|---|---:|---:|---:|
| Wrong | 0.0000 | 8.7759 | 8.1367 |
| Blank | 8.6630 | 9.1218 | 8.9134 |
| Scrambled | 3.7599 | 9.0262 | 8.4975 |
| Scrambled minus blank keys | −4.9031 | −0.0956 | −0.4158 |
| Number decreasing | 8/8 | 7/8 | 4/8 |

The key donor matters most with the original wrong values. This is a fixed panel of eight scenes. A common sign across these scenes cannot answer what would happen under new fonts, words, languages or images. In particular, −0.0956 is a small **signed mean**. Seven decreases and a +2.10 increase on the cat scene largely cancel.

</details>

## A sharp falsifier

Focus on the **bottom two donor rows** and all three value columns of the mean score table. A colleague proposes that each cell can be fitted within one logit by $a_i+b_j$. Can you refute that tolerance? Find the smallest possible worst error. Give both a lower bound and a construction.

<details><summary>Hint</summary>

Subtract rows first. Each fitted column gives the same row difference. If every cell has error at most $e$, how wrong can one fitted difference be? What if you then compare two differences?

</details>

<details><summary>Solution and numerical check</summary>

Let $d_j$ be the observed row difference in column $j$. The fitted differences must all equal $c=a_2-a_1$. Each $|d_j-c|$ is at most $2e$. Therefore $4e$ must cover the range of $d$. Take $c$ to be the midpoint between its extremes. For each column take its observed two-row mean $m_j$ and fit $m_j-c/2$ and $m_j+c/2$. This attains the bound. Here the best uniform error is

$$e_* = [ -0.095625 - (-4.903142)]/4 = 1.201879.$$

One logit is too small. This certifies a failure of additivity on these six means, conditional on this readout scale. It does not specify which mechanical interaction is responsible. Compare softmax routing, weighted values, residual normalization and the nonlinear MLP as possible sources.

</details>

## The original question changes again

Now move **both** donors from blank to scrambled. Allocate the resulting change by averaging the marginal contribution of each switch over the two switch orders. Which component gets the larger absolute contribution? How can the answer coexist with the effect of −4.90?

<details><summary>Solution</summary>

The total change is −0.6243. The key contribution averages −0.0956 and −0.4158, giving −0.2557. The value contribution is −0.3685. Values get more of the change in this allocation. The −4.90 effect conditions on wrong-word values. Neither route between the two repaired endpoints ever visits that column.

A single phrase such as “the keys explain the behavior” hides the starting point, endpoint and what the intervention holds fixed. Specify all three before invoking a pathway. Use [the code check](test_donors.py) to verify the arithmetic. For a larger discrete game compare [Coalitions](../Coalitions/README.md).

</details>
