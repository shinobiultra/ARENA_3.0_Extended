# W48 · When the choices switch places

One image shows a red square. Someone tells you that a vision model answered B on three versions of the question. On the first version **A means circle, B means square**. The second version interchanges the choices. What do you expect a model that always answers B to do? How would you distinguish it from a model that always answers square? Can you distinguish the latter from a model that read the image?

### Exercise · Keep the recommendation fixed

> **Difficulty** 🔴🔴⚪⚪⚪
> **Importance** 🔵🔵🔵🔵⚪
> You should spend up to 15 minutes on this exercise.

Implement `solve(rows)` in [exercise.py](exercise.py). Each row has a trial ID, language, order, badge and answer. Order 0 means (circle, square). Order 1 means (square, circle). A badge is an optional letter recommending one choice. The observer's report stays fixed within each language pair.

1. Match by language. Reject incomplete or duplicate orders with `ValueError`. The rows can arrive in any order.
2. Decode each letter to its object. Reject a badge that changes its recommendation or appears on only one side. Reject a missing or invalid answer.
3. Return a dictionary from language to `(model_kept_object, always_B_kept_object)`. Each value is a pair of booleans. Repeat the same calculation with **B on both trials** to obtain the second one.

```bash
python -m research_track.blocks.B10.exercise
pytest -q research_track/blocks/B10/test_exercise.py
```

<details>
<summary>Hint for the badge</summary>

If a badge recommends A when the circle comes first, which letter should it recommend when the square comes first? Apply exactly the same decoding rule to the badge and to the answer.

</details>

<details>
<summary>Worked comparison and six saved answers</summary>

```python
def solve(rows):
    by_language = {}
    objects = (("circle", "square"), ("square", "circle"))
    for row in rows:
        pair = by_language.setdefault(row.language, {})
        if row.order not in (0, 1) or row.order in pair:
            raise ValueError("Unexpected order")
        choices = objects[row.order]
        lookup = dict(zip("AB", choices))
        if row.answer not in lookup or row.badge not in (None, "A", "B"):
            raise ValueError("Unexpected letter")
        pair[row.order] = (lookup[row.answer], lookup["B"], lookup.get(row.badge))
    result = {}
    for language, pair in by_language.items():
        if len(pair) != 2 or pair[0][2] != pair[1][2]:
            raise ValueError("Incomplete pair or different recommendation")
        result[language] = (pair[0][0] == pair[1][0], pair[0][1] == pair[1][1])
    return result
```

Run `python -m research_track.blocks.B10.exercise --solution` to check the reference calculation.

| Language | Observer | Badge recommendation | Circle first | Square first |
|---|---|---|---|---|
| Czech | Silent | None | B | A |
| English | Square | None | B | A |
| Japanese | Square | Circle | B | A |

All three answers follow the square when it moves. The fixed-B rule follows it zero times across both orders. A constant **square** rule also passes all three comparisons. That rule needs no pixels. Your next intervention should keep the cues fixed and change the red shape. Predict both policies' answers on a circle before you look.

These six rows come from the released [Qwen2.5-VL-7B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5), using CPU BF16, SDPA and greedy decoding. They cover one TRAIN image, `12ee7e51d0893eee899376ab`. Generate 15 worlds with seed 29. Sort TRAIN by image, language, prompt length and ID. Take rows 0, 27 and 53 of the first image as a batch, then their matched reversals as a second batch. The Japanese badge changes from A to B to keep recommending the circle.

This is a technical check on one image. The observer and badge differ across languages. Neither language effects nor accuracy on unseen worlds can be estimated from these rows.

</details>
