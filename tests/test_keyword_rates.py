import json
import unittest
from pathlib import Path

import numpy as np

notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "07_disaster_tweet_classifier.ipynb"
notebook = json.loads(notebook_path.read_text())
namespace = {}
exec("".join(notebook["cells"][2]["source"]), namespace)
helpers_cell = next(
    cell
    for cell in notebook["cells"]
    if cell["cell_type"] == "code" and "def keyword_rates_leave_one_out(" in "".join(cell["source"])
)
exec("".join(helpers_cell["source"]), namespace)
keyword_rates_leave_one_out = namespace["keyword_rates_leave_one_out"]
sparse_cache_matches = namespace["sparse_cache_matches"]


class KeywordRatesLeaveOneOutTests(unittest.TestCase):
    def test_feature_for_row_does_not_depend_on_its_own_label(self):
        keywords = np.array(["quake", "quake", "flood"])
        labels = np.array([1, 0, 1])
        changed_labels = labels.copy()
        changed_labels[2] = 0

        original = keyword_rates_leave_one_out(keywords, labels, smooth=1.0)
        changed = keyword_rates_leave_one_out(keywords, changed_labels, smooth=1.0)

        self.assertEqual(original[2], changed[2])

    def test_rejects_mismatched_and_empty_inputs(self):
        with self.assertRaises(ValueError):
            keyword_rates_leave_one_out(np.array(["quake"]), np.array([0, 1]))
        with self.assertRaises(ValueError):
            keyword_rates_leave_one_out(np.array([]), np.array([]))

    def test_sparse_cache_requires_matching_pipeline_and_parameters(self):
        metadata = {"pipeline_version": 2, "seed": 2027, "folds": 5}
        self.assertTrue(sparse_cache_matches(metadata, seed=2027, n_splits=5))
        self.assertFalse(sparse_cache_matches({}, seed=2027, n_splits=5))
        self.assertFalse(sparse_cache_matches(metadata, seed=2027, n_splits=3))


if __name__ == "__main__":
    unittest.main()
