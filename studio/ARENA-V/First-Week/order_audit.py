"""Recompute the letter-versus-slot comparison with the saved arrays and NumPy."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
MAPS = [('hidden', 'red', 'blue'), ('red', 'hidden', 'blue'),
        ('hidden', 'blue', 'red'), ('blue', 'hidden', 'red')] * 2
ORDERS = ['ABC'] * 4 + ['BAC'] * 4


def prompt_ids(order, book, side):
    """The question changes side, placement changes whole pairs, the final instruction stays fixed."""
    names = {'red': 2382, 'blue': 4461, 'hidden': 5631}
    ids = [1, 11126, 42, 49189, 49152] + [49190] * 64
    ids += [49189, 2122, 359, 827, 9214, 30, 19684, 1530, 5631, 30,
            1812, 2380, 314, 260, [2049, 1048][side], 8253, 47]
    for letter in order:
        i = 'ABC'.index(letter)
        ids += [[330, 389, 340][i], 42, names[book[i]], 30]
    return ids + [19842, 351, 915, 582, 4386, 30, 49279, 198, 9519, 9531, 42, 19842, 42]


def layout(i):
    """Recover geometry IDs including the rounding of the panel half-width."""
    rng = np.random.default_rng(99823 + i)
    spans = [(94,163), (88,136), (192,321), (-15,16), (225,255), (8,52), (110,166), (236,256)]
    width, *rest = [int(rng.integers(low, high)) for low, high in spans]
    return (width // 2, *rest)


def verify(z):
    if not __debug__:
        raise RuntimeError('Run without -O so the checks execute.')
    cfg = json.loads(str(z['cfg']))
    assert cfg['size'] == 500
    assert cfg['revision'] == '753c1752602b5e739af7a7fa6947a635051897a3'
    assert cfg['weights'] == 'd05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2'
    def digest(file):
        return hashlib.sha256((ROOT / file).read_bytes()).hexdigest()
    assert cfg['code'] == digest('replicate_order.py')
    assert cfg['panels'] == digest('panels.py')
    manifest = (ROOT / 'order-registered.txt').read_text(encoding='utf-8').splitlines()
    for file in ('Order-design.md', 'Oral.md'):
        assert f'{digest(file)}  {file}' in manifest
    assert len({layout(i) for i in range(76)}) == 76
    np.testing.assert_equal(z['scenes'], np.arange(144, 152))
    np.testing.assert_equal(z['books'], MAPS)
    np.testing.assert_equal(z['orders'], ORDERS)
    np.testing.assert_equal(z['letters'], [330, 389, 340])
    expected = [prompt_ids(o, b, q) for o, b in zip(ORDERS, MAPS) for q in range(2)]
    np.testing.assert_equal(z['ids'], expected)
    # Scene, colored side, assignment, queried side, measurement site.
    shape = (8, 2, 8, 2, 2)
    for key, dims in {'top': shape, 'mass': shape, 'logits': shape+(3,), 'last': shape+(960,),
                      'mid': shape[:-1]+(960,), 'gain': (960,), 'weight': (3,960), 'eps': ()}.items():
        assert z[key].shape == dims and np.isfinite(z[key]).all(), key
    assert z['last'].dtype == z['logits'].dtype == np.float32
    assert z['eps'] > 0 and z['mass'].min() >= 0 and z['mass'].max() <= 1.00001
    h = z['last'].astype(float)
    replay = (h * z['gain']) @ z['weight'].T / np.sqrt((h*h).mean(-1, keepdims=True) + z['eps'])
    np.testing.assert_allclose(z['logits'], replay, atol=.002, rtol=0)
    for j, letter in enumerate(z['letters']):
        rows = z['logits'][z['top'] == letter]
        np.testing.assert_equal(rows[:, j], rows.max(-1))
    print('Maximum logit replay error', abs(replay - z['logits']).max())


def compare(z, c_visible):
    # Score the same letters in both orders. The output vocabulary never swaps.
    logits = z['logits'][..., 1, :].astype(float)
    s = logits[..., 0] - logits[..., 1]
    d = (s[:, 0, :, 1] + s[:, 1, :, 0] - s[:, 0, :, 0] - s[:, 1, :, 1]) / 2
    eo = np.empty((8, 2, 2))  # scene, order, E or O
    hits = np.zeros((8, 2, 2), dtype=int)  # scene, order, A or B hidden
    for i, scene in enumerate(z['scenes']):
        color = 'red' if scene % 2 == 0 else 'blue'
        for j, order in enumerate(('ABC', 'BAC')):
            plus, minus = [k for k in range(8) if ORDERS[k] == order
                           and (MAPS[k][2] == color) == c_visible]
            assert MAPS[plus][0] == MAPS[minus][1] == 'hidden'
            a, b = d[i, plus], d[i, minus]
            eo[i, j] = [(a + b) / 2, (a - b) / 2]
            for t, k in enumerate((plus, minus)):
                visible_id = z['letters'][MAPS[k].index(color)]
                hidden_id = z['letters'][MAPS[k].index('hidden')]
                target = np.where(np.eye(2, dtype=bool), visible_id, hidden_id)
                hits[i, j, t] = np.sum(z['top'][i, :, k, :, 1] == target)
    return eo, hits


def report(z):
    totals = np.zeros(2, dtype=int)
    for control in (False, True):
        eo, hits = compare(z, control)
        print('\nC names the', 'visible color (control)' if control else 'absent color (forecast)')
        print('Scene        E_ABC      O_ABC      E_BAC      O_BAC')
        for scene, values in zip(z['scenes'], eo):
            print(f'{scene:5}', *(f'{x:10.6f}' for x in values.flat))
        abc, bac = eo[:, :, 0].T
        letter, slot = abs(abc - bac), abs(abc + bac)
        wins = int((slot < letter).sum())
        print('Lower error among eight scenes. Letter', (letter < slot).sum(),
              'slot', wins, 'ties', (slot == letter).sum())
        print('Mean absolute error in logits. Letter', letter.mean(), 'slot', slot.mean())
        for j, order in enumerate(('ABC', 'BAC')):
            a, b = hits[:, j].sum(0)
            print(f'{order} correct tokens. A hidden {a}/32, B hidden {b}/32, total {a+b}/64')
        print('Both orders', hits.sum(), '/ 128')
        totals += hits.sum((0, 2))
        if not control:
            print('At least six slot wins', wins >= 6, 'Brier loss', round((.60 - int(wins >= 6))**2, 2))
    print(f'Across both conditions. ABC {totals[0]}/128, BAC {totals[1]}/128, overall {totals.sum()}/256')


if __name__ == '__main__':
    source = sys.argv[1] if len(sys.argv) > 1 else ROOT / 'order.npz'
    with np.load(source, allow_pickle=False) as rec:
        data = dict(rec)
    verify(data)
    report(data)
