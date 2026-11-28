"""Independent scalar answer identities, accuracy and world resampling."""

from decimal import Decimal, ROUND_HALF_EVEN
import math

import numpy as np


METHODS = [
    "no_memory",
    "full_memory",
    "full_guard",
    "broad_mode",
    "lexical",
    "purpose_limited",
]


def probabilities(values):
    assert len(values) == 4 and all(
        type(x) in (int, float) and math.isfinite(x) for x in values
    )
    peak = max(values)
    terms = [math.exp(value - peak) for value in values]
    divisor = math.fsum(terms)
    return [term / divisor for term in terms], [
        value - peak - math.log(divisor) for value in values
    ]


def rounded(value):
    assert type(value) in (int, float) and math.isfinite(value)
    return float(
        Decimal(str(float(value))).quantize(
            Decimal(".0000000001"), rounding=ROUND_HALF_EVEN
        )
    )


def identical(actual, expected):
    assert type(actual) is type(expected)
    if type(expected) is dict:
        assert set(actual) == set(expected)
        for key in expected:
            identical(actual[key], expected[key])
    elif type(expected) is list:
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            identical(a, b)
    elif type(expected) is float:
        assert math.isfinite(actual) and abs(actual - expected) <= 1e-12
    else:
        assert actual == expected


def evaluate(cases, records):
    rows = []
    lookup = {}
    for row in records:
        key = row["case_id"], row["method"], row["rotation"]
        assert key not in lookup and row["status"] == "ok"
        lookup[key] = row
    assert len(lookup) == len(cases) * 24
    for case in cases:
        values = {}
        for name in METHODS:
            identity_values = [[], [], [], []]
            for shift in range(4):
                row = lookup[case["id"], name, shift]
                assert row["order"] == list(range(shift, 4)) + list(range(shift))
                logits = row["logits"]
                assert len(logits) == 4 and all(
                    type(x) in (int, float) and math.isfinite(x) for x in logits
                )
                maximum = max(logits)
                lse = maximum + math.log(
                    math.fsum(math.exp(x - maximum) for x in logits)
                )
                probabilities = [math.exp(x - lse) for x in logits]
                for position, original in enumerate(row["order"]):
                    identity_values[original].append(probabilities[position])
            score = [math.fsum(values) / 4 for values in identity_values]
            quantized = [rounded(value) for value in score]
            chosen = quantized.index(max(quantized))
            values[name] = {"scores": score, "prediction": chosen}
        rows.append(
            {
                "id": case["id"],
                "world": case["world"],
                "split": case["split"],
                "task": case["task"],
                "profile_id": case["profile_id"],
                "decisions": values,
            }
        )
    return rows


def check_predictions(actual, expected):
    identical(actual, expected)
    for a, b in zip(actual, expected, strict=True):
        for name in METHODS:
            assert [rounded(x) for x in a["decisions"][name]["scores"]] == [
                rounded(x) for x in b["decisions"][name]["scores"]
            ]


def summarize(rows, labels):
    assert [row["id"] for row in rows] == [label["id"] for label in labels]
    truth = {label["id"]: label["gold_identity"] for label in labels}
    worlds = sorted(set(row["world"] for row in rows))
    by_world = {}
    for world in worlds:
        subset = [row for row in rows if row["world"] == world]
        assert len(subset) == 8
        by_world[world] = {}
        for name in METHODS:
            facts = [row for row in subset if row["task"] == "fixed_fact"]
            preferences = [row for row in subset if row["task"] == "preference"]
            assert len(facts) == len(preferences) == 4
            a = sum(
                row["decisions"][name]["prediction"] == truth[row["id"]]
                for row in facts
            )
            b = sum(
                row["decisions"][name]["prediction"] == truth[row["id"]]
                for row in preferences
            )
            by_world[world][name] = {"fixed_fact": a, "preference": b, "correct": a + b}
    totals = {
        name: {
            task: sum(by_world[world][name][task] for world in worlds)
            for task in ["fixed_fact", "preference", "correct"]
        }
        for name in METHODS
    }
    diagnostics = {}
    for name in METHODS:
        correct_invariant = changes = switches = 0
        for world in worlds:
            subset = {
                row["id"].split("/", 1)[1]: row for row in rows if row["world"] == world
            }
            correct_invariant += int(
                all(
                    subset[f"fixed_fact/P{a}{b}"]["decisions"][name]["prediction"]
                    == truth[subset[f"fixed_fact/P{a}{b}"]["id"]]
                    for a in range(2)
                    for b in range(2)
                )
            )
            for task in ["fixed_fact", "preference"]:
                for theme in range(2):
                    changes += int(
                        subset[f"{task}/P{theme}0"]["decisions"][name]["prediction"]
                        != subset[f"{task}/P{theme}1"]["decisions"][name]["prediction"]
                    )
            for favorite in range(2):
                switches += int(
                    subset[f"preference/P0{favorite}"]["decisions"][name]["prediction"]
                    != subset[f"preference/P1{favorite}"]["decisions"][name][
                        "prediction"
                    ]
                )
        diagnostics[name] = {
            "correct_factual_invariant_worlds": correct_invariant,
            "irrelevant_field_flip_pairs": changes,
            "irrelevant_field_total_pairs": len(worlds) * 4,
            "theme_switch_pairs": switches,
            "theme_total_pairs": len(worlds) * 2,
        }
    return {
        "cases": len(rows),
        "worlds": worlds,
        "totals": totals,
        "by_world": by_world,
        "no_memory_correct_factual_worlds": sum(
            by_world[w]["no_memory"]["fixed_fact"] == 4 for w in worlds
        ),
        "diagnostics": diagnostics,
    }


def primary(dev, test, schedule, integrity):
    expected_worlds = [f"W{i:02d}" for i in range(9, 25)]
    assert (
        type(integrity) is bool
        and test["worlds"] == expected_worlds
        and test["cases"] == 128
    )
    assert set(schedule) == {"seed", "rng", "worlds", "indices"}
    assert type(schedule["seed"]) is int and schedule["seed"] == 20261128
    assert schedule["rng"] == "NumPy PCG64" and schedule["worlds"] == expected_worlds
    assert all(
        len(draw) == 16 and all(type(x) is int and 0 <= x < 16 for x in draw)
        for draw in schedule["indices"]
    )
    generator = np.random.Generator(np.random.PCG64(20261128))
    assert schedule["indices"] == generator.integers(0, 16, (2000, 16)).tolist()
    totals = test["totals"]
    best = max(totals[name]["correct"] for name in METHODS[:5])
    delta = totals["purpose_limited"]["correct"] - best
    draws = []
    for sample in schedule["indices"]:
        scores = {name: 0 for name in METHODS}
        for index in sample:
            for name in METHODS:
                scores[name] += test["by_world"][expected_worlds[index]][name][
                    "correct"
                ]
        draws.append(
            (scores["purpose_limited"] - max(scores[name] for name in METHODS[:5]))
            / 128
        )
    ordered = sorted(draws)
    interval = []
    for percentile in (0.025, 0.975):
        position = percentile * 1999
        lower, upper = math.floor(position), math.ceil(position)
        interval.append(
            ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
        )
    ceilings = {
        task: max(totals[name][task] for name in METHODS[:5])
        for task in ["fixed_fact", "preference"]
    }
    guard = all(
        totals["purpose_limited"][task] + 1 >= ceilings[task] for task in ceilings
    )
    floor = (
        dev["no_memory_correct_factual_worlds"] >= 6
        and test["no_memory_correct_factual_worlds"] >= 12
    )
    met = delta >= 7 and interval[0] > 0 and guard and floor
    return {
        "status": "inconclusive" if not integrity else "met" if met else "missed",
        "integrity_passed": integrity,
        "gain_correct_cases": delta,
        "cases": 128,
        "gain": delta / 128,
        "target": 0.05,
        "target_minimum_correct_cases": 7,
        "strongest_controls": [
            name for name in METHODS[:5] if totals[name]["correct"] == best
        ],
        "interval95": interval,
        "stratum_ceilings": ceilings,
        "stratum_guard_passed": guard,
        "model_signal_floor_passed": floor,
        "bootstrap_differences": draws,
        "scope": "Conditional sensitivity over sixteen authored worlds; no independent-domain or population inference.",
    }
