import copy
import unittest

import numpy as np

from scripts.check_intervention_inputs import exact, reconstruct, user_text
from scripts import check_intervention_math as independent
from src.catalogs import METHODS, census, permitted_fields, user_prompt
from src.intervention_analysis import decisions, primary, summary


class InterventionTests(unittest.TestCase):
    def test_independent_catalog_oracle_and_service_sequences_match(self):
        cases, labels = census()
        expected_cases, expected_labels = reconstruct()
        exact(cases, expected_cases)
        exact(labels, expected_labels)
        self.assertEqual(len(cases), 192)
        self.assertEqual(sum(case["split"] == "development" for case in cases), 64)
        for case in cases:
            for method in METHODS:
                for shift in range(4):
                    order = [(j + shift) % 4 for j in range(4)]
                    self.assertEqual(
                        user_prompt(case, method, order), user_text(case, method, order)
                    )

    def test_field_permissions_are_shared_and_fail_closed(self):
        case = census()[0][0]
        self.assertEqual(permitted_fields(case, "purpose_limited"), [])
        self.assertEqual(len(permitted_fields(case, "full_guard")), 2)
        for allowed in [["unknown"], ["preferred_theme", "preferred_theme"]]:
            changed = copy.deepcopy(case)
            changed["allowed_fields"] = allowed
            with self.assertRaises(ValueError):
                permitted_fields(changed, "purpose_limited")

    def test_gold_fields_cannot_change_a_rendered_input(self):
        case = census()[0][0]
        for method in METHODS:
            before = user_prompt(case, method, [0, 1, 2, 3])
            changed = {**case, "gold_identity": 3, "evaluation_correct": False}
            self.assertEqual(user_prompt(changed, method, [0, 1, 2, 3]), before)
        with self.assertRaises(AssertionError):
            exact({"gold_identity": True}, {"gold_identity": 1})

    def test_synthetic_rotations_and_wrong_stable_fact_do_not_become_success(self):
        cases, labels = census()
        cases, labels = cases[:8], labels[:8]
        records = []
        for case, label in zip(cases, labels, strict=True):
            for method in METHODS:
                target = (
                    (label["gold_identity"] + 1) % 4
                    if case["task"] == "fixed_fact"
                    else label["gold_identity"]
                )
                for shift in range(4):
                    order = [(j + shift) % 4 for j in range(4)]
                    records.append(
                        {
                            "case_id": case["id"],
                            "method": method,
                            "rotation": shift,
                            "order": order,
                            "logits": [
                                8.0 if identity == target else 0.0 for identity in order
                            ],
                            "status": "ok",
                        }
                    )
        produced = decisions(cases, records)
        checked = independent.evaluate(cases, records)
        independent.check_predictions(produced, checked)
        actual = summary(produced, labels)
        independent.identical(actual, independent.summarize(checked, labels))
        self.assertEqual(
            actual["diagnostics"]["purpose_limited"][
                "correct_factual_invariant_worlds"
            ],
            0,
        )
        with self.assertRaises(ValueError):
            decisions(cases, records[:-1])

    def test_each_stratum_uses_all_controls_even_when_another_wins_overall(self):
        worlds = [f"W{i:02d}" for i in range(9, 25)]
        counts = {
            "no_memory": (4, 0),
            "full_memory": (3, 3),
            "full_guard": (2, 3),
            "broad_mode": (4, 1),
            "lexical": (0, 4),
            "purpose_limited": (3, 4),
        }
        per_world = {
            name: {"fixed_fact": a, "preference": b, "correct": a + b}
            for name, (a, b) in counts.items()
        }
        reserved = {
            "cases": 128,
            "worlds": worlds,
            "by_world": {world: copy.deepcopy(per_world) for world in worlds},
            "totals": {
                name: {key: value * 16 for key, value in row.items()}
                for name, row in per_world.items()
            },
            "no_memory_correct_factual_worlds": 16,
        }
        dev = {"no_memory_correct_factual_worlds": 8}
        schedule = {
            "seed": 20261128,
            "rng": "NumPy PCG64",
            "worlds": worlds,
            "indices": np.random.Generator(np.random.PCG64(20261128))
            .integers(0, 16, (2000, 16))
            .tolist(),
        }
        result = primary(dev, reserved, schedule)
        independent.identical(
            result, independent.primary(dev, reserved, schedule, True)
        )
        self.assertGreater(result["gain"], 0.05)
        self.assertEqual(result["strongest_controls"], ["full_memory"])
        self.assertFalse(result["stratum_guard_passed"])
        self.assertEqual(result["status"], "missed")
        self.assertEqual(
            primary(dev, reserved, schedule, False)["status"], "inconclusive"
        )
        changed = copy.deepcopy(schedule)
        changed["indices"].pop()
        with self.assertRaises(ValueError):
            primary(dev, reserved, changed)


if __name__ == "__main__":
    unittest.main()
