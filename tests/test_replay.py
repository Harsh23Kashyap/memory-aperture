import math
import unittest

from src.replay import metrics, parse_list


class ReplayTests(unittest.TestCase):
    def test_five_repeated_recommendations_keep_occurrence_denominator(self):
        result = metrics([["same"] * 5, ["same"] * 5])
        self.assertEqual(result["unique"], 1)
        self.assertEqual(result["top5_coverage"], 1)
        self.assertEqual(result["rows_with_repeated_item"], 2)
        self.assertEqual(result["entropy_nats"], 0)

    def test_disjoint_lists_have_ten_items_and_half_top_coverage(self):
        result = metrics([[str(i) for i in range(5)], [str(i) for i in range(5, 10)]])
        self.assertEqual(result["unique"], 10)
        self.assertEqual(result["top5_coverage"], 0.5)
        self.assertAlmostEqual(result["entropy_nats"], math.log(10))

    def test_normalization_is_a_separate_sensitivity(self):
        rows = [["A", "a", "Ａ", " a ", "A"]]
        self.assertEqual(metrics(rows)["unique"], 4)
        self.assertEqual(metrics(rows, True)["unique"], 1)

    def test_no_responses_has_undefined_metrics(self):
        self.assertIsNone(metrics([]))

    def test_literal_wrappers_and_invalid_items(self):
        value = ["a", "b", "c", "d", "e"]
        self.assertEqual(parse_list(repr(repr(repr(value))))[0], value)
        self.assertEqual(parse_list(repr(["a"] * 4))[1], "not_five_items")
        self.assertEqual(
            parse_list(repr(["a", "b", "c", "d", " "]))[1], "non_string_or_empty_item"
        )
        self.assertEqual(
            parse_list("__import__('os').system('false')")[1], "invalid_literal"
        )


if __name__ == "__main__":
    unittest.main()
