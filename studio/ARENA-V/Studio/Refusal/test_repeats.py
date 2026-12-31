"""Reproduce the repeated-image sensitivity calculation from R3, standard library only."""
import ast
from fractions import Fraction as F
import json
from pathlib import Path
import sys


def extract(path):
    records = []
    with path.open(encoding="utf-8") as file:
        document = json.load(file)
    for cell in document['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                if stmt.targets[0].id == 'counts' and isinstance(stmt.value, ast.Call):
                    records.append(ast.literal_eval(stmt.value.args[0]))
    assert len(records) == 1
    return records[0]


def validate(pattern, cap, targets):
    """Pattern tuples are (number of images, refusals per image, total per image)."""
    assert sum(m for m, r, n in pattern) == 630
    assert all(0 <= r <= n <= cap and m >= 0 for m, r, n in pattern)
    assert sum(m*r for m, r, n in pattern) == targets[0]
    assert sum(m*(n-r) for m, r, n in pattern) == targets[1]
    # Give a missing first-row image the extremal value 1 for the last calculation.
    return sum(m * (F(r, n) if n else 1) for m, r, n in pattern) / 630


def cap_five(target, high):
    short = sum(target) - 629 * 5
    k = short if high else 0
    full, part = divmod(target[0] - k, 5)
    pattern = [(1, k, short), (full, 5, 5), (1, part, 5), (628-full, 0, 5)]
    return validate(pattern, 5, target)


def run(root):
    counts = extract(root / '03-Criterion-solutions.ipynb')
    assert counts == extract(root / '03-Criterion.ipynb')
    assert counts == [[178, 2969], [187, 2962], [967, 2181], [1336, 1812], [115, 529]]
    low, high = counts[0], counts[3]
    assert sum(map(sum, counts)) == 13236
    left = cap_five(high, False) - cap_five(low, True)
    right = cap_five(high, True) - cap_five(low, False)
    assert (left, right) == (F(1155, 3150), F(1160, 3150))
    first = validate([(178, 1, 1), (257, 0, 7), (195, 0, 6)], 7, low)
    seventh = validate([(190, 7, 7), (1, 6, 7), (55, 0, 5), (384, 0, 4)], 7, high)
    eighth = validate([(167, 8, 8), (423, 0, 4), (40, 0, 3)], 8, high)
    assert seventh - first == F(1, 49) == (F(1336, 7)-178)/630
    assert eighth - first == -F(11, 630) == (F(1336, 8)-178)/630
    absent = validate([(178, 1, 1), (335, 0, 7), (104, 0, 6), (13, 0, 0)], 7, low)
    assert seventh - absent == -F(1, 4410) < 0 < (F(1336, 7)-178-12)/630
    print('Cap five, both ends', left, right)
    print('Cap seven, cap eight, then seven with missing images', seventh-first, eighth-first, seventh-absent)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
