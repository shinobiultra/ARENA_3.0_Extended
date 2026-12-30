"""CPU checks for the real-block pilot. No accelerator, images or downloads needed."""
from unittest import TestCase, main, skipUnless
from unittest.mock import patch
import torch

import pilot


class TestPilot(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_packing_and_tail(self):
        x = torch.arange(24, dtype=torch.float64).view(2, 6, 2)
        donor = -2*x-1
        snapshot = x.clone()
        probe = torch.tensor([[2., 3.], [-1., 5.]])
        sizes = []

        def readout(a, w, p):
            if a.ndim == 4:
                sizes.append(a.shape[1])
            return (a.sum(-2)*p).sum(-1)

        with patch.object(pilot.clip, "margin", readout):
            baseline, scores = pilot.packed(x, donor, {}, probe, 4)
        self.assertEqual(sizes, [5, 3])
        torch.testing.assert_close(x, snapshot)
        torch.testing.assert_close(scores[..., 0], baseline[:, None].expand(-1, 6))
        for index in range(6):
            expected = snapshot.clone()
            expected[:, index] = donor[:, index]
            torch.testing.assert_close(scores[:, index, 1], readout(expected, {}, probe))

    def test_changes_ties_threshold_and_winner(self):
        ref = torch.tensor([[.25, -.5, .125, 0.]])
        scores = torch.tensor([[[1., 1.5], [1., 1.], [1., .875], [1., 1.]]])
        report = pilot.compare(ref, torch.tensor([.75]), scores, [("x", "y")])
        self.assertEqual(report["strict_flips"], 1)
        self.assertEqual(report["measured_zeros"], 2)
        self.assertEqual(report["sign_changes_including_zeros"], 2)
        self.assertEqual(report["strong_reference_count"], 1)
        self.assertEqual(report["strong_reference_sign_changes"], 1)
        self.assertEqual(report["changed_threshold_membership"], 2)
        self.assertEqual(report["max_unedited_batch_shift"], .25)
        self.assertEqual(report["signs_changed_by_baseline"], 3)
        self.assertEqual(report["separate_baseline_sign_changes"], 2)
        self.assertEqual(report["winners"][0]["reference_site"], 1)
        self.assertEqual(report["winners"][0]["measured_site"], 0)
        scores[0, 3, 0] = torch.inf
        with self.assertRaises(ValueError):
            pilot.compare(ref, torch.tensor([.75]), scores, [("x", "y")])

    @skipUnless(pilot.clip.BLOCK.exists(), pilot.clip.SETUP)
    def test_real_effects(self):
        out = pilot.pilot(chunk=17, repeats=1)
        self.assertEqual(out["largest_group_input_bytes"], 2*18*50*768*4)
        self.assertNotIn("peak_allocated", out["timing"])
        self.assertGreater(out["timing"]["mean_wall_ms"], 0.)
        obs = out["versus_cpu_fp32"]
        self.assertEqual(obs["sites"], 100)
        self.assertLess(obs["max_abs_effect_error"], .001)
        self.assertEqual(obs["strong_reference_count"], 6)
        self.assertEqual(obs["strong_reference_sign_changes"], 0)
        self.assertEqual([(i["scene"], i["foil"], i["measured_site"]) for i in obs["winners"]],
                         [("coffee", "cat", 39), ("cat", "rocket", 38)])
        for winner, effect in zip(obs["winners"], [5.8634, 6.9917]):
            self.assertAlmostEqual(winner["measured_at_reference_site"], effect, delta=.001)

    def test_bad_args(self):
        for opts in [dict(chunk=0), dict(chunk=51), dict(repeats=0), dict(scenes=9)]:
            with self.assertRaises(ValueError):
                pilot.pilot(**opts)


if __name__ == "__main__":
    main()
