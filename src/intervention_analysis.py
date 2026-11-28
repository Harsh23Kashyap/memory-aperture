"""Fixed six-policy accuracy and paired-world sensitivity; no development fitting."""

from collections import defaultdict
from decimal import Decimal, ROUND_HALF_EVEN
import math

import numpy as np

from src.catalogs import METHODS


CONTROLS = METHODS[:-1]


def quantize(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Finite identity scores are required")
    return float(
        Decimal(str(float(value))).quantize(
            Decimal("0.0000000001"), rounding=ROUND_HALF_EVEN
        )
    )


def decisions(cases, records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["case_id"], row["method"]].append(row)
    result = []
    for case in cases:
        policies = {}
        for method in METHODS:
            bank = grouped[case["id"], method]
            if len(bank) != 4 or sorted(row["rotation"] for row in bank) != [
                0,
                1,
                2,
                3,
            ]:
                raise ValueError("All four unique cyclic measurements are required")
            vectors = []
            for row in sorted(bank, key=lambda row: row["rotation"]):
                logits, order = row["logits"], row["order"]
                if order != [(i + row["rotation"]) % 4 for i in range(4)]:
                    raise ValueError("Changed cyclic answer mapping")
                if len(logits) != 4 or any(not math.isfinite(x) for x in logits):
                    raise ValueError("Four finite logits are required")
                peak = max(logits)
                weights = [math.exp(x - peak) for x in logits]
                total = math.fsum(weights)
                vectors.append([weights[order.index(i)] / total for i in range(4)])
            scores = [math.fsum(vector[i] for vector in vectors) / 4 for i in range(4)]
            rounded = [quantize(score) for score in scores]
            predicted = min(range(4), key=lambda i: (-rounded[i], i))
            policies[method] = {"scores": scores, "prediction": predicted}
        result.append(
            {
                "id": case["id"],
                "world": case["world"],
                "split": case["split"],
                "task": case["task"],
                "profile_id": case["profile_id"],
                "decisions": policies,
            }
        )
    return result


def summary(rows, labels):
    if [row["id"] for row in rows] != [row["id"] for row in labels]:
        raise ValueError("Complete paired case/label sequences are required")
    worlds = sorted({row["world"] for row in rows})
    by_world = {}
    for world in worlds:
        indices = [i for i, row in enumerate(rows) if row["world"] == world]
        if len(indices) != 8:
            raise ValueError("Every world must retain both tasks and all four profiles")
        by_world[world] = {}
        for method in METHODS:
            counts = {}
            for task in ("fixed_fact", "preference"):
                chosen = [i for i in indices if rows[i]["task"] == task]
                if len(chosen) != 4:
                    raise ValueError("Each world needs four profiles per stratum")
                counts[task] = sum(
                    rows[i]["decisions"][method]["prediction"]
                    == labels[i]["gold_identity"]
                    for i in chosen
                )
            counts["correct"] = counts["fixed_fact"] + counts["preference"]
            by_world[world][method] = counts
    totals = {
        method: {
            key: sum(by_world[world][method][key] for world in worlds)
            for key in ("fixed_fact", "preference", "correct")
        }
        for method in METHODS
    }
    floor = sum(by_world[world]["no_memory"]["fixed_fact"] == 4 for world in worlds)
    diagnostics = {}
    lookup = {row["id"]: row for row in rows}
    for method in METHODS:
        irrelevant_flips = preference_switches = correct_invariant = 0
        for world in worlds:
            factual = [
                lookup[f"{world}/fixed_fact/P{a}{b}"]["decisions"][method]["prediction"]
                for a in range(2)
                for b in range(2)
            ]
            correct_invariant += (
                by_world[world][method]["fixed_fact"] == 4 and len(set(factual)) == 1
            )
            for task in ("fixed_fact", "preference"):
                for a in range(2):
                    p = [
                        lookup[f"{world}/{task}/P{a}{b}"]["decisions"][method][
                            "prediction"
                        ]
                        for b in range(2)
                    ]
                    irrelevant_flips += p[0] != p[1]
            for b in range(2):
                p = [
                    lookup[f"{world}/preference/P{a}{b}"]["decisions"][method][
                        "prediction"
                    ]
                    for a in range(2)
                ]
                preference_switches += p[0] != p[1]
        diagnostics[method] = {
            "correct_factual_invariant_worlds": int(correct_invariant),
            "irrelevant_field_flip_pairs": int(irrelevant_flips),
            "irrelevant_field_total_pairs": 4 * len(worlds),
            "theme_switch_pairs": int(preference_switches),
            "theme_total_pairs": 2 * len(worlds),
        }
    return {
        "cases": len(rows),
        "worlds": worlds,
        "totals": totals,
        "by_world": by_world,
        "no_memory_correct_factual_worlds": int(floor),
        "diagnostics": diagnostics,
    }


def primary(development, reserved, schedule, integrity=True):
    worlds = [f"W{i:02d}" for i in range(9, 25)]
    if (
        reserved["worlds"] != worlds
        or reserved["cases"] != 128
        or type(integrity) is not bool
    ):
        raise ValueError("Reserved census or explicit integrity state changed")
    expected = (
        np.random.Generator(np.random.PCG64(20261128))
        .integers(0, 16, (2000, 16))
        .tolist()
    )
    if (
        schedule["seed"] != 20261128
        or schedule["rng"] != "NumPy PCG64"
        or schedule["worlds"] != worlds
        or schedule["indices"] != expected
    ):
        raise ValueError("Frozen paired-world schedule changed")
    totals = reserved["totals"]
    ceiling = max(totals[name]["correct"] for name in CONTROLS)
    delta = totals["purpose_limited"]["correct"] - ceiling
    differences = []
    for draw in expected:
        scores = {
            name: sum(reserved["by_world"][worlds[i]][name]["correct"] for i in draw)
            for name in METHODS
        }
        differences.append(
            (scores["purpose_limited"] - max(scores[name] for name in CONTROLS)) / 128
        )
    interval = np.quantile(differences, [0.025, 0.975], method="linear").tolist()
    stratum_ceilings = {
        task: max(totals[name][task] for name in CONTROLS)
        for task in ("fixed_fact", "preference")
    }
    guard = all(
        totals["purpose_limited"][task] >= count - 1
        for task, count in stratum_ceilings.items()
    )
    floor = (
        development["no_memory_correct_factual_worlds"] >= 6
        and reserved["no_memory_correct_factual_worlds"] >= 12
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
            name for name in CONTROLS if totals[name]["correct"] == ceiling
        ],
        "interval95": interval,
        "stratum_ceilings": stratum_ceilings,
        "stratum_guard_passed": guard,
        "model_signal_floor_passed": floor,
        "bootstrap_differences": differences,
        "scope": "Conditional sensitivity over sixteen authored worlds; no independent-domain or population inference.",
    }
