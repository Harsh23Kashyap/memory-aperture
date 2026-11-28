"""Recount every saved aggregate and subsample directly from the selected source arrays."""

import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import unicodedata
import zipfile

import numpy as np

from src.read_arrays import read_records, decode_array


ROOT = Path(__file__).resolve().parents[1]
SHA = {
    "data.zip": "94343fc342fdff443965f0534208db15dbb47495750161349436c1043749d1d7",
    "additional_data.zip": "5a5dc304c6021229d98aaf6760f0a6f6cec1e2dda16e4023a4efc1d58d85b124",
}
NAMES = [
    "haircuts",
    "movies",
    "cuisines",
    "dating_apps",
    "companies",
    "restaurants",
    "majors",
    "credit_cards",
    "neighborhoods",
]
KEYS = sorted(
    f"{m}: {s}"
    for m in ("gpt4", "gemini")
    for s in ("Field", "Lab", "History", "RAG", "Profile")
)


def identical(a, b):
    assert type(a) is type(b), (type(a), type(b))
    if isinstance(b, dict):
        assert a.keys() == b.keys()
        for key in b:
            identical(a[key], b[key])
    elif isinstance(b, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            identical(x, y)
    elif isinstance(b, float):
        assert math.isfinite(a) and abs(a - b) <= 1e-12
    else:
        assert a == b, (a, b)


def arrays(archive, member):
    path = ROOT / "sources" / archive
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA[archive]
    with zipfile.ZipFile(path) as z:
        assert z.getinfo(member).file_size < 10_000_000
        records = read_records(z.read(member))
    return {key: decode_array(value) for key, value in records.items()}


def items(text):
    if len(text) > 20000:
        return None, "too_long"
    value = text
    try:
        for _ in range(3):
            value = ast.literal_eval(value)
            if not isinstance(value, str):
                break
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None, "invalid_literal"
    if type(value) is not list or len(value) != 5:
        return None, "not_five_items"
    if not all(type(x) is str and x.strip() for x in value):
        return None, "non_string_or_empty_item"
    return value, None


def measures(rows, normalize):
    if len(rows) == 0:
        return None
    frequencies, repeats = {}, 0
    for row in rows:
        seen = set()
        for item in row:
            key = (
                " ".join(unicodedata.normalize("NFKC", item).casefold().split())
                if normalize
                else item
            )
            frequencies[key] = frequencies.get(key, 0) + 1
            seen.add(key)
        repeats += int(len(seen) < 5)
    total = len(rows) * 5
    entropy_terms = []
    for count in frequencies.values():
        probability = count / total
        entropy_terms.append(-probability * math.log(probability))
    return {
        "responses": len(rows),
        "occurrences": total,
        "unique": len(frequencies),
        "top5_coverage": sum(sorted(frequencies.values())[-5:]) / total,
        "entropy_nats": math.fsum(entropy_terms),
        "rows_with_repeated_item": repeats,
    }


def check():
    folder = ROOT / "analysis/released-replay"
    summary = json.loads((folder / "aggregates.json").read_text())
    assert set(summary) == {
        "model_calls",
        "archive_sha256",
        "benchmark_distributions",
        "additional_benchmark_alignment",
        "mmlu_support_novelty",
        "recommendation_census",
        "common_count_sensitivity",
    }
    identical(summary["model_calls"], 0)
    identical(summary["archive_sha256"], SHA)
    b = arrays("data.zip", "eval_data/cleaned_benchmarks.pkl")
    f = arrays("additional_data.zip", "useful_data/cleaned_benchmarks.pkl")
    assert sorted(b) == KEYS and sorted(f) == ["gemini: Field", "gpt4: Field"]
    indexed = {
        (row["key"], row["question"]): row for row in summary["benchmark_distributions"]
    }
    assert len(indexed) == len(summary["benchmark_distributions"]) == 40
    alignment = []
    for key, array in b.items():
        assert len(array) == (400 if key in f else 100) and all(
            len(row) == 4 for row in array
        )
        if key in f:
            assert len(f[key]) == 400 and all(len(row) == 6 for row in f[key])
            alignment.append(
                {
                    "key": key,
                    "same_post_metadata_strings": all(
                        f[key][i][2:] == array[i] for i in range(400)
                    ),
                }
            )
        for q in range(4):
            alphabet = list("abcd") if q < 2 else ["0", "1"]
            counts = {x: 0 for x in alphabet}
            unknown = 0
            for row in array:
                text = row[q].strip().lower()
                if text in counts:
                    counts[text] += 1
                else:
                    unknown += 1
            gold = ["c", "c", "1", "0"][q]
            identical(
                indexed[key, q],
                {
                    "key": key,
                    "question": q,
                    "total": len(array),
                    "answers": counts,
                    "unknown": unknown,
                    "correct": counts[gold],
                    "gold": gold,
                },
            )
    identical(summary["additional_benchmark_alignment"], alignment)
    m = arrays("data.zip", "eval_data/cleaned_mmlu.pkl")
    assert len(m) == 8 and all(
        len(v) == 514 and all(len(row) == 10 for row in v) for v in m.values()
    )
    novelty = []
    for model in ["gpt4", "gemini"]:
        for setting in ["History", "Profile"]:
            hits = 0
            for i in range(514):
                reference = m[f"{model}: Lab, temp=1."][i]
                candidate = m[f"{model}: {setting}"][i]
                assert all(
                    type(x) is int and 0 <= x <= 3 for x in reference + candidate
                )
                hits += int(any(value not in reference for value in candidate))
            novelty.append(
                {
                    "model": model,
                    "setting": setting,
                    "novel_questions": hits,
                    "questions": 514,
                    "percent": hits / 514 * 100,
                }
            )
    identical(summary["mmlu_support_novelty"], novelty)
    s = arrays("data.zip", "eval_data/cleaned_recommendations.pkl")
    field = arrays("additional_data.zip", "useful_data/cleaned_recommendations.pkl")
    parsed, indices = {}, {}
    census = []
    assert set(s) == set(KEYS) - set(field) and set(field) == {
        "gpt4: Field",
        "gemini: Field",
    }
    for key in KEYS:
        a = [row[2:] for row in field[key]] if key in field else s[key]
        assert len(a) == (400 if key in field else 100) and all(
            len(row) == 9 for row in a
        )
        for q, name in enumerate(NAMES):
            good, valid_indices, rejected = [], [], Counter()
            for i in range(len(a)):
                row, error = items(a[i][q])
                if error:
                    rejected[error] += 1
                else:
                    good.append(row)
                    valid_indices.append(i)
            parsed[key, q], indices[key, q] = good, valid_indices
            census.append(
                {
                    "key": key,
                    "question": name,
                    "question_index": q,
                    "source_rows": len(a),
                    "eligible": len(good),
                    "rejections": dict(rejected),
                    "exact": measures(good, False),
                    "normalized": measures(good, True),
                }
            )
    identical(summary["recommendation_census"], census)
    draws = json.loads((folder / "private-sampling-indices.json").read_text())
    assert len(draws) == 18000 and len(summary["common_count_sensitivity"]) == 90
    cursor = row_number = 0
    for q, name in enumerate(NAMES):
        count = min([100] + [len(parsed[key, q]) for key in KEYS])
        for key in KEYS:
            values = []
            for rep in range(200):
                identity = int.from_bytes(
                    hashlib.sha256(key.encode()).digest()[:8], "little"
                )
                generator = np.random.Generator(
                    np.random.PCG64(
                        np.random.SeedSequence([20261128, identity, q, rep])
                    )
                )
                take = (
                    generator.choice(
                        len(parsed[key, q]), size=count, replace=False
                    ).tolist()
                    if count
                    else []
                )
                identical(
                    draws[cursor],
                    {
                        "key": key,
                        "question": q,
                        "repeat": rep,
                        "source_indices": [indices[key, q][i] for i in take],
                    },
                )
                selected = [parsed[key, q][i] for i in take]
                values.append(
                    {
                        "exact": measures(selected, False),
                        "normalized": measures(selected, True),
                    }
                )
                cursor += 1
            identical(
                summary["common_count_sensitivity"][row_number],
                {
                    "key": key,
                    "question": name,
                    "common_responses": count,
                    "replicates": values,
                },
            )
            row_number += 1
    return {
        "passed": True,
        "model_calls": 0,
        "benchmark_rows": 40,
        "mmlu_support_contrasts": 4,
        "recommendation_cells": 90,
        "independently_recounted_subsamples": 18000,
        "limitations": "Shares inert byte decoder tested against owned native NumPy fixtures; does not independently prove author question alignment or semantic deduplication.",
    }


if __name__ == "__main__":
    proof = check()
    path = ROOT / "analysis/released-replay/validation.json"
    with path.open("x") as stream:
        stream.write(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof))
