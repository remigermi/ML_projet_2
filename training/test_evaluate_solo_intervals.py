"""Small checks for time boundaries and one-to-one event matching."""

import unittest

import pandas as pd

from training.evaluate_solo_intervals import match_intervals, merge_intervals, predicted_intervals


class IntervalEvaluationTests(unittest.TestCase):
    def test_positive_run_uses_midpoints_and_track_edges(self):
        frame = pd.DataFrame({
            "window_id": [0, 1, 2, 3],
            "start_time": [0, 2.5, 5, 7.5],
            "end_time": [5, 7.5, 10, 12.5],
            "prediction": [0, 1, 1, 0],
        })
        self.assertEqual(predicted_intervals(frame, "prediction"), [(3.75, 8.75)])
        frame["prediction"] = [1, 0, 0, 1]
        self.assertEqual(predicted_intervals(frame, "prediction"), [(0.0, 3.75), (8.75, 12.5)])

    def test_missing_window_id_breaks_positive_run(self):
        frame = pd.DataFrame({
            "window_id": [0, 1, 3],
            "start_time": [0, 2.5, 7.5],
            "end_time": [5, 7.5, 12.5],
            "prediction": [1, 1, 1],
        })
        self.assertEqual(predicted_intervals(frame, "prediction"), [(0.0, 7.5), (7.5, 12.5)])

    def test_binary_reference_merges_touching_instrument_intervals(self):
        self.assertEqual(merge_intervals([(5, 10), (0, 5), (8, 12), (20, 22)]), [(0, 12), (20, 22)])

    def test_one_to_one_match(self):
        self.assertEqual(len(match_intervals([(0, 20)], [(0, 10), (10, 20)], 0.5)), 1)
        self.assertEqual(len(match_intervals([(0, 10), (20, 30)], [(0, 10), (20, 30)], 0.5)), 2)


if __name__ == "__main__":
    unittest.main()
