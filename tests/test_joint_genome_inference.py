"""Regression coverage for released reconstruction and genome output geometry."""

import unittest

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from genatator_core.joint.genome_output import final_records
from genatator_core.joint.genome_tracks import RC_CHANNELS, binary_auc, reconstruct, update_track, window_plan
from genatator_core.postprocess import pair_intervals
from genatator_core.joint.genome_tracks import find_intervals


class JointGenomeInferenceTests(unittest.TestCase):
    def test_overlap_and_reverse_complement_match_scalar_update(self):
        plan = window_plan(30, 7, 3.0, 0.5, 1.5, False)
        random = np.random.default_rng(42)
        windows = []
        scalar = np.full((2, 6, 30), np.nan, dtype=np.float32)
        for start, end, reverse in plan:
            offsets = np.array([(0, 0), (0, 3), (3, 5), (5, 10), (10, 14), (14, 17), (0, 0)])
            scores = random.random((len(offsets), 6), dtype=np.float32)
            windows.append((offsets, scores))
            for (lo, hi), row in zip(offsets[1:-1], scores[1:-1], strict=True):
                a, b = (end - hi, end - lo) if reverse else (start + lo, start + hi)
                a, b = max(0, min(a, 30)), max(0, min(b, 30))
                for channel, new in enumerate(row):
                    current = scalar[int(reverse), channel, a:b]
                    if len(current):
                        current[:] = float(new) if np.isnan(current).any() else (float(current.mean()) + float(new)) / 2
        expected = 0.5 * (np.nan_to_num(scalar[0]) + np.nan_to_num(scalar[1, list(RC_CHANNELS)]))
        actual = np.empty_like(expected)
        reconstruct(30, plan, windows.__getitem__, actual)
        np.testing.assert_array_equal(actual, expected)

    def test_overlapping_token_offsets_update_sequentially(self):
        offsets = np.array([(0, 0), (1, 4), (2, 5), (0, 0)])
        scores = np.array([[0.0], [0.8], [0.2], [0.0]], dtype=np.float32)
        actual = np.full((1, 6), np.nan, dtype=np.float32)
        update_track(actual, offsets, scores, (0, 6, False))
        np.testing.assert_allclose(actual, [[np.nan, 0.8, 0.2, 0.2, 0.2, np.nan]], equal_nan=True)

    def test_finding_mode_matches_existing_peak_and_region_rules(self):
        tracks = np.zeros((6, 200), dtype=np.float32)
        tracks[0, 10] = tracks[2, 80] = 1
        tracks[4, 10:80] = 1
        settings = {"low_pass_fraction": 1.0, "peak_distance": 1, "zero_fraction_drop_threshold": 0.0}
        expected = pair_intervals(tracks[:4], tracks[4:], "chr20", 2_000_000, 10, 0.5, 0.0,
                                  lp_frac=1.0, pk_prom=0.15, pk_dist=1)
        actual, candidates, _ = find_intervals(tracks, "chr20", settings, finding_only=True)
        self.assertEqual(actual, expected)
        self.assertEqual(candidates, 1)
        full, _, _ = find_intervals(tracks, "chr20", settings, finding_only=False)
        self.assertEqual(full, [{"chrom": "chr20", "start": 10, "end": 80, "strand": "+"}])

    def test_auc_preserves_ties_across_blocks(self):
        truth = np.array([True, False, False, True, True, False])
        scores = np.array([0.2, 0.3, 0.4, 0.4, 0.2, 0.8], dtype=np.float32)
        actual = binary_auc(truth, scores, block_size=2)
        self.assertAlmostEqual(actual["roc_auc"], roc_auc_score(truth, scores))
        self.assertAlmostEqual(actual["pr_auc"], average_precision_score(truth, scores))

    def test_grouping_and_reverse_cds_phase(self):
        row = dict(chrom="chr20", strand="-", transcript_type="mRNA")
        result = list(final_records([
            dict(row, start=10, end=40, exons=[[0, 5], [20, 30]], cds=[[0, 5], [20, 27]]),
            dict(row, start=9, end=40, exons=[[0, 6], [21, 31]], cds=[[0, 6], [21, 28]]),
            dict(row, start=38, end=55, exons=[[0, 17]], cds=[]),
        ]))
        self.assertEqual([row["start"] for row in result], [9, 38])
        self.assertEqual(len({record["gene_id"] for record in result}), 1)
        self.assertEqual(result[0]["cds_phases"], {(21, 28): 0, (0, 6): 2})


if __name__ == "__main__":
    unittest.main()
