# Which countries changed answers?

Two methods each scored 33 out of 42 in W55. Did they get the same 33 right?
Open [the paired predictions](w55_first_token.csv) and filter `copy_minus_typed` to
the nonzero rows. A **+1** means only the copy got the first token right. A **−1**
means only the typed name did.

| W55 list | Both right | Copy only | Typed only | Neither | Copy vs typed |
|---|---:|---|---|---:|---|
| Original 42 | 32 | Jamaica | Netherlands | 8 | 33 vs 33 |
| Extra 48 | 21 | Mexico | Venezuela, Albania, Kenya | 23 | 22 vs 24 |

For the extra names, the gap is (1 − 3) / 48, or **−4.17 percentage points**.
Each hit compares the top token ID with the first token of the answer after a leading
space. For Kenya the target is just ` N`. The table cannot tell us whether GPT-2
would have completed *Nairobi*.

[W55](../w55.py) copies the last token's state from the country name after four
blocks into the prompt's ` x` position after one block. The typed condition puts
the country name directly in the prompt. The name has a leading space. Both the
separate name and the prompt begin with a start token. We use both lists from
`not_on_the_list`, including all 48 extra names.

## Why W04b has 36 rows to score

[The Germany example](w04b_germany.csv) starts with [39 names](../../B01/w04.py).
[W04b](../../B01/w04b.py) first checks the unedited prompt. GPT-2 picked Zurich
for Switzerland, Toronto for Canada and Sydney for Australia. The remaining 36
have `kept=1`. Each donates its state after eight blocks to the previous retained
name, wrapping around. Follow the `recipient` column to see where each state went.

The four hit columns ask whether the recipient produced the **donor's capital**.
Wine alone and wine plus a random step each scored 0/36. Adding the shared step
and copying the original prompt state each scored 36/36. Blank cells mark excluded
names. Only 33 retained names also appear in W55's original list. France, Italy
and Japan serve as examples in W55. Across the 33 shared names, W55 scored 27
copied and 28 typed. The prompts and interventions differ between exercises.

## Where the rows came from

These are new CPU measurements using source `070421d83ccc5600b297d3d4f7b504785c07df71`
and GPT-2 Small (`gpt2`, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`).
The run used PyTorch 2.15.0 and Transformers 5.27.1. The totals match
[W04b](../../B01/results/W04b.json) and [W55](W55.json). The original 42 copied
tokens also match [the saved decoded predictions](W55_ways.json). The totals
alone cannot identify exclusions or which countries switched.

From the repository root, summarize the CSVs and check their pairings without a model.

```sh
python -m research_track.labs.country_rows
python -m pytest -q research_track/labs/test_country_rows.py
```

With the pinned weights and tokenizer already cached, [the replay](../../../labs/country_rows.py)
compares both tables offline on CPU. Add `--save-to my-rows` to write the regenerated
CSVs to a new directory. The saved course files stay untouched.

```sh
python -m research_track.labs.country_rows --replay
```
