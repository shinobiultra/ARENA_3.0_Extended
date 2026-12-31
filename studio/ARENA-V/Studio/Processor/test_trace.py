"""Offline cross-checks for the saved arrays and the analytical controls."""
from itertools import groupby
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

import tiles


def decode():
    """Unpack by painting patches one by one. Invert normalization to uint8."""
    with np.load(Path(__file__).with_name("reference.npz"), allow_pickle=False) as data:
        grid, rows = data["grid"], data["pixels"]
    np.testing.assert_array_equal(grid, [[1,8,12], [1,8,12], [1,4,8], [1,4,6]])
    np.testing.assert_equal((rows.dtype, rows.shape), (np.float32, (248,1176)))
    cursor, images = 0, []
    for _, h, w in grid:
        rgb = np.zeros((14*h, 14*w, 3), np.uint8)
        for top in range(0, 14*h, 28):
            for left in range(0, 14*w, 28):
                for dy, dx in ((0,0), (0,14), (14,0), (14,14)):
                    pair = rows[cursor].reshape(3, 2, 14, 14)
                    np.testing.assert_array_equal(pair[:,0], pair[:,1])
                    intensity = (pair[:,0].transpose(1,2,0)*tiles.STD + tiles.MEAN)*255
                    np.testing.assert_allclose(intensity, np.rint(intensity), atol=3e-5, rtol=0)
                    assert np.all((intensity >= -.001) & (intensity <= 255.001))
                    y, x = top + dy, left + dx
                    rgb[y:y+14,x:x+14] = np.rint(intensity)
                    cursor += 1
        images.append(rgb)
    np.testing.assert_equal(cursor, len(rows))
    return images


class TestTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = decode()

    def test_inverse(self):
        for raw, decoded in zip(tiles.inputs(), self.images, strict=True):
            target = Image.fromarray(raw).resize(decoded.shape[1::-1], Image.Resampling.BICUBIC)
            np.testing.assert_array_equal(np.asarray(target), decoded)

    def test_corner(self):
        a,b = self.images[:2]
        changed = np.any(a != b, axis=-1)
        cells, counts = np.unique(
            [6*(y//28) + x//28 for y,x in np.argwhere(changed)], return_counts=True
        )
        np.testing.assert_array_equal(cells, [7,8,13,14])
        np.testing.assert_array_equal(counts, [89,9,8,1])
        self.assertTrue(changed[56,56])
        before, after = tiles.inputs()[:2]
        single,rest = before.copy(),after.copy()
        single[49,52] = after[49,52]
        rest[49,52] = before[49,52]
        for raster, changed_pixel in ((before,False),(rest,False),(single,True),(after,True)):
            corners = Image.fromarray(raster).resize((168,112), Image.Resampling.BICUBIC)
            expected = (80,100,205) if changed_pixel else (79,100,206)
            self.assertEqual(corners.getpixel((56,56)), expected)
        label = (before != after).any(2).astype(np.uint8)*255
        for method, expected in ((Image.Resampling.NEAREST,49),(Image.Resampling.BICUBIC,81)):
            resized = np.asarray(Image.fromarray(label).resize((168,112), method))
            y,x = np.nonzero(resized)
            self.assertEqual(len(y), expected)
            self.assertEqual(set((y//28)*6 + x//28), {7})

    def test_windows(self):
        with np.load(Path(__file__).with_name("reference.npz"), allow_pickle=False) as data:
            order, cuts = data["order"], data["cuts"]
        # A stable sort by (image ID, window row, window column) retains
        # row-major order inside each nonempty window.
        address = [(i,y//112,x//112) for i,a in enumerate(self.images)
                   for y in range(0,len(a),28) for x in range(0,a.shape[1],28)]
        expected = sorted(range(len(address)), key=address.__getitem__)
        np.testing.assert_array_equal(order, expected)
        lengths = [sum(4 for _ in group) for _,group in groupby(sorted(address))]
        np.testing.assert_array_equal(cuts, np.cumsum([0]+lengths))

    def test_controls(self):
        images, labels = tiles.panel()
        variants = tiles.variants(images)
        self.assertEqual(set(map(tuple,labels)), {(-1,-1),(-1,1),(1,-1),(1,1)})
        np.testing.assert_array_equal(variants["cropped"],images)
        # A tile swap preserves the multiset of whole RGB pixels.
        def colors(row):
            return sorted(map(tuple,row.reshape(-1,3)))
        for original, swapped in zip(images, variants["swapped"], strict=True):
            self.assertEqual(colors(original), colors(swapped))
        delta = {k:variants[k].astype(int) - images for k in ("erased","fixed","matched")}
        for name in ("fixed","matched"):
            self.assertFalse(delta[name][:,:28].any())
            np.testing.assert_array_equal(
                np.sort(delta[name].reshape(4,-1,3), axis=1),
                np.sort(delta["erased"].reshape(4,-1,3), axis=1),
            )
        self.assertEqual(len(np.unique(delta["fixed"],axis=0)),1)
        self.assertEqual(len(np.unique(delta["matched"],axis=0)),4)


if __name__ == "__main__":
    unittest.main()
