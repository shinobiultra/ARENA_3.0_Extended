"""Offline checks for the supplied CLIP inputs, even without the optional checkpoint."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import block
import extract


class TestInputs(unittest.TestCase):
    def test_recorded_inputs(self):
        self.assertEqual(extract.recorded_inputs().shape, (4, 8, 50, 768))

    def test_unrecognized_checkpoint_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'other.bin'
            out = Path(folder) / 'block.npz'
            source.write_bytes(b'wrong checkpoint')
            with patch.object(extract.torch, 'load') as reader:
                with self.assertRaisesRegex(ValueError, 'Wrong checkpoint'):
                    extract.prepare(source, out)
                reader.assert_not_called()
            self.assertFalse(out.exists())

    def test_missing_block_points_to_setup(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / 'block.npz'
            with patch.object(block, 'BLOCK', missing):
                with self.assertRaisesRegex(FileNotFoundError, 'extract.py --checkpoint'):
                    block.load(path=missing)


if __name__ == '__main__':
    unittest.main()
