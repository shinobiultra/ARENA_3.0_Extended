# Four photos, two exports, one missing key

**Five minutes after [Zero 00](00-Triage.ipynb).** Two copies of a visual classifier produce the same histogram of signed margins. Both predict class 1 on half the photos. An engineer wants to sign off on the faster copy. Before running any code, decide whether **every single answer** could have changed.

A camera batch is sorted to reduce padding. The patch IDs come from a separate question queue. Each photo has two candidate patches. The table shows class 1 minus class 0 at each patch and the question supplied for that photo. The labels here are invented for this check.

| Photo | Patch 0 | Patch 1 | Requested patch | Correct class |
|---|---:|---:|---:|---:|
| A | 1 | −1 | 0 | 1 |
| B | −1 | 3 | 0 | 0 |
| C | −3 | 3 | 1 | 1 |
| D | 1 | −3 | 1 | 0 |

Write the four margins in order C, D, A, B. First reorder both photos and patch IDs, then reorder only the photos while leaving the question queue untouched. Keep the labels attached to the photos. Predict the number of correct answers in each case. What should the gradient of the sum of margins reveal?

<details><summary>Check in the same kernel as Zero 00</summary>

Use your `read` and `gradient`. We store the class 0 logit as zero so the second logit equals the margin.

```python
import torch as t
m = t.tensor([[1.,-1.],[-1.,3.],[-3.,3.],[1.,-3.]], dtype=t.float64)
s = t.stack([t.zeros_like(m), m], dim=-1).requires_grad_()
p = t.tensor([0,0,1,1])
target = t.tensor([1,0,1,0])
order = t.tensor([2,3,0,1])
aligned = read(s[order], p[order])
stale = read(s[order], p)

t.testing.assert_close(aligned, read(s,p)[order])
t.testing.assert_close(aligned.sort().values, stale.sort().values)
assert ((aligned > 0) == target[order]).all()
assert ((stale > 0) != target[order]).all()
for result in (aligned, stale):
    print(result.tolist(), "correct", int(((result > 0) == target[order]).sum()))

for request in (p[order], p):
    z = s[order].detach().requires_grad_()
    probe = gradient(z, request, z.new_ones(4))
    t.testing.assert_close(probe, t.autograd.grad(read(z,request).sum(), z)[0])
    print("class 1 gradient by patch", probe[...,1], sep="\n")
```

The aligned margins are **3, −3, 1, −1**. The stale queue gives **−3, 1, −1, 3**. The empirical distributions coincide exactly, including their means, variances and every quantile. The four decisions switch from correct to wrong. Any summary of the unordered margins alone must give the same result.

In the first run, the gradient at each row’s requested patch is (−1, 1) and the unused patch has (0, 0). In the second, those patch locations exchange roles on all four photos. The two computations each have a correct derivative for their own inputs. Agreement with autograd alone cannot tell you which queue was intended.

</details>

**Tomorrow.** If the same photo is queried twice, a photo ID alone no longer identifies a request. Which extra field do you keep? Check that a complete request key occurs once per condition before joining the exports. Re-sort all fields together as one control. Leave a known stale field as a second control. Name a dataset where that second check would have no power.

<details><summary>Example defense</summary>

Keep a unique question occurrence within a photo, and the draw ID if several samples answer each request. Preserve the request key across the reference and intervention. Validate that the key sets agree, both are unique, and the expected patch and target match for each key. A joint reorder should permute the output vector in the same way and leave a pooled score invariant. A broken join can remain invisible if both patches always have identical scores, or if the reorder exchanges only requests with the same patch ID.

Use the same argument before joining original and edited predictions in [Zero 03](03-Training.ipynb). A separate [paired uncertainty check](../Math/Returns.md#m24) shows how a missing join also changes what an error bar can mean.

</details>
