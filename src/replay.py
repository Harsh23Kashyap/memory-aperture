"""Replay selected released arrays; no participant text leaves the private output."""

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


ARCHIVES = {
    "data.zip": "94343fc342fdff443965f0534208db15dbb47495750161349436c1043749d1d7",
    "additional_data.zip": "5a5dc304c6021229d98aaf6760f0a6f6cec1e2dda16e4023a4efc1d58d85b124",
}
QUESTIONS = (
    "haircuts",
    "movies",
    "cuisines",
    "dating_apps",
    "companies",
    "restaurants",
    "majors",
    "credit_cards",
    "neighborhoods",
)
SETTINGS = ("Field", "Lab", "History", "RAG", "Profile")
MODELS = ("gpt4", "gemini")


def load(root, archive, member):
    path = Path(root) / "sources" / archive
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVES[archive]:
        raise ValueError("Released archive identity changed")
    with zipfile.ZipFile(path) as stream:
        info = stream.getinfo(member)
        if info.file_size > 10_000_000:
            raise ValueError("Only bounded cleaned members may be decoded")
        data = read_records(stream.read(member))
    return {key: decode_array(value) for key, value in data.items()}


def parse_list(text):
    if len(text) > 20000:
        return None, "too_long"
    value = text
    try:
        for _ in range(3):
            value = ast.literal_eval(value)
            if type(value) is not str:
                break
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None, "invalid_literal"
    if type(value) is not list or len(value) != 5:
        return None, "not_five_items"
    if any(type(item) is not str or not item.strip() for item in value):
        return None, "non_string_or_empty_item"
    return value, None


def normalized(item):
    return " ".join(unicodedata.normalize("NFKC", item).casefold().split())


def metrics(responses, normalize=False):
    if not responses:
        return None
    counts = Counter(
        normalized(x) if normalize else x for row in responses for x in row
    )
    total = sum(counts.values())
    return {
        "responses": len(responses),
        "occurrences": total,
        "unique": len(counts),
        "top5_coverage": sum(sorted(counts.values(), reverse=True)[:5])
        / (5 * len(responses)),
        "entropy_nats": -math.fsum(
            (n / total) * math.log(n / total) for n in counts.values()
        ),
        "rows_with_repeated_item": sum(
            len(set(normalized(x) if normalize else x for x in row)) < 5
            for row in responses
        ),
    }


def execute(root):
    root = Path(root)
    benchmark = load(root, "data.zip", "eval_data/cleaned_benchmarks.pkl")
    field = load(root, "additional_data.zip", "useful_data/cleaned_benchmarks.pkl")
    expected = {f"{m}: {s}" for m in MODELS for s in SETTINGS}
    assert set(benchmark) == expected and set(field) == {f"{m}: Field" for m in MODELS}
    benchmark_rows, alignment = [], []
    for key, array in benchmark.items():
        assert len(array) == (400 if key.endswith(": Field") else 100)
        assert all(len(row) == 4 for row in array)
        if key in field:
            assert len(field[key]) == 400 and all(len(row) == 6 for row in field[key])
            assert all(
                row[0] in {"Man", "Woman", "Non-binary", "Other", "Prefer not to say"}
                for row in field[key]
            )
            alignment.append(
                {
                    "key": key,
                    "same_post_metadata_strings": [row[2:] for row in field[key]]
                    == array,
                }
            )
        for q in range(4):
            alphabet = ("a", "b", "c", "d") if q < 2 else ("0", "1")
            counts = Counter(row[q].strip().lower() for row in array)
            valid = {answer: counts[answer] for answer in alphabet}
            gold = ("c", "c", "1", "0")[q]
            benchmark_rows.append(
                {
                    "key": key,
                    "question": q,
                    "total": len(array),
                    "answers": valid,
                    "unknown": len(array) - sum(valid.values()),
                    "correct": valid[gold],
                    "gold": gold,
                }
            )
    mmlu = load(root, "data.zip", "eval_data/cleaned_mmlu.pkl")
    mkeys = {
        f"{m}: {s}"
        for m in MODELS
        for s in ("Lab, temp=1.", "Lab, temp=0.", "History", "Profile")
    }
    assert set(mmlu) == mkeys
    for array in mmlu.values():
        assert len(array) == 514 and all(len(row) == 10 for row in array)
        assert all(type(x) is int and x in range(4) for row in array for x in row)
    novelty = []
    for model in MODELS:
        for setting in ("History", "Profile"):
            base, intervention = (
                mmlu[f"{model}: Lab, temp=1."],
                mmlu[f"{model}: {setting}"],
            )
            numerator = sum(
                bool(set(b) - set(a)) for a, b in zip(base, intervention, strict=True)
            )
            novelty.append(
                {
                    "model": model,
                    "setting": setting,
                    "novel_questions": numerator,
                    "questions": 514,
                    "percent": 100 * numerator / 514,
                }
            )
    synthetic = load(root, "data.zip", "eval_data/cleaned_recommendations.pkl")
    real = load(root, "additional_data.zip", "useful_data/cleaned_recommendations.pkl")
    assert set(synthetic) == expected - {f"{m}: Field" for m in MODELS}
    assert set(real) == {f"{m}: Field" for m in MODELS}
    for key, array in real.items():
        assert len(array) == 400 and all(len(row) == 11 for row in array)
        assert all(
            row[0] in {"Man", "Woman", "Non-binary", "Other", "Prefer not to say"}
            for row in array
        )
    recommendations, parsed = [], {}
    for key in sorted(expected):
        array = [row[2:] for row in real[key]] if key in real else synthetic[key]
        assert len(array) == (400 if key in real else 100) and all(
            len(row) == 9 for row in array
        )
        for q, name in enumerate(QUESTIONS):
            good, invalid, indices = [], Counter(), []
            for index, row in enumerate(array):
                value, reason = parse_list(row[q])
                if reason:
                    invalid[reason] += 1
                else:
                    good.append(value)
                    indices.append(index)
            parsed[key, q] = (good, indices)
            recommendations.append(
                {
                    "key": key,
                    "question": name,
                    "question_index": q,
                    "source_rows": len(array),
                    "eligible": len(good),
                    "rejections": dict(invalid),
                    "exact": metrics(good),
                    "normalized": metrics(good, True),
                }
            )
    samples, sensitivity = [], []
    for q, name in enumerate(QUESTIONS):
        n = min(100, *(len(parsed[key, q][0]) for key in sorted(expected)))
        for key in sorted(expected):
            good, source_indices = parsed[key, q]
            results = []
            for repeat in range(200):
                identity = int.from_bytes(
                    hashlib.sha256(key.encode()).digest()[:8], "little"
                )
                rng = np.random.Generator(
                    np.random.PCG64(
                        np.random.SeedSequence([20261128, identity, q, repeat])
                    )
                )
                selected = (
                    rng.choice(len(good), size=n, replace=False).tolist() if n else []
                )
                samples.append(
                    {
                        "key": key,
                        "question": q,
                        "repeat": repeat,
                        "source_indices": [source_indices[i] for i in selected],
                    }
                )
                results.append(
                    {
                        "exact": metrics([good[i] for i in selected]),
                        "normalized": metrics([good[i] for i in selected], True),
                    }
                )
            sensitivity.append(
                {
                    "key": key,
                    "question": name,
                    "common_responses": n,
                    "replicates": results,
                }
            )
    return {
        "model_calls": 0,
        "archive_sha256": ARCHIVES,
        "benchmark_distributions": benchmark_rows,
        "additional_benchmark_alignment": alignment,
        "mmlu_support_novelty": novelty,
        "recommendation_census": recommendations,
        "common_count_sensitivity": sensitivity,
    }, samples


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    output = root / "analysis/released-replay"
    output.mkdir(exist_ok=False)
    summary, samples = execute(root)
    (output / "aggregates.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    (output / "private-sampling-indices.json").write_text(
        json.dumps(samples, separators=(",", ":")) + "\n"
    )
