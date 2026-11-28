"""Independent saved-input, native-receipt and scalar recount; no producer imports."""

import argparse
import json
import math
from pathlib import Path
import subprocess

from scripts.check_intervention_inputs import digest, inspect, read, unique
import hashlib

from scripts import check_intervention_math as scalar


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reject(value):
    raise ValueError("Nonfinite JSON constant: " + value)


ROOT = Path(__file__).resolve().parents[1]
TOTAL = {"development": 1536, "reserved": 3072}
FIELDS = {
    "logits",
    "tokens",
    "native_call",
    "observed_calls",
    "actual_shape",
    "actual_input_ids",
    "observed_input_sha256",
    "mask",
    "use_cache",
    "runtime_sha256",
    "model_sha256",
    "elapsed_ms",
    "vocabulary_size",
    "full_logsumexp",
    "full_vocabulary_argmax",
    "full_vocabulary_maximum",
    "option_probability_mass",
    "full_maximum_is_option",
}
META = {
    "key",
    "case_id",
    "world",
    "split",
    "method",
    "rotation",
    "order",
    "input_sha256",
    "prefix_sha256",
    "freeze_sha256",
}
GATE_NAMES = (
    "started.json",
    "native.jsonl",
    "complete.json",
    "bank.json",
    "native-recheck.json",
    "choice.json",
    "validation.json",
)


def exact(actual, expected):
    """No numeric tolerance or Python bool/int equivalence for receipt identities."""
    assert type(actual) is type(expected)
    if type(expected) is dict:
        assert set(actual) == set(expected)
        for key in expected:
            exact(actual[key], expected[key])
    elif type(expected) is list:
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            exact(a, b)
    else:
        assert actual == expected


def finite(value, lower=None):
    assert type(value) in (int, float) and math.isfinite(value)
    assert lower is None or value >= lower


def integer(value, lower=0):
    assert type(value) is int and value >= lower


def seal(root):
    root = Path(root)
    value = read(root / "freeze.json")
    assert set(value) == {"state", "input_commit", "files"}
    assert value["state"] == "prospective; zero corpus model calls"
    assert len(value["input_commit"]) == 40
    names = {
        "PROTOCOL.md",
        "SOURCE_COVERAGE.md",
        "requirements.lock",
        "scientific-files.json",
        "INTERVENTION_EXECUTION.md",
        "results/released-replay-summary.json",
    }
    for folder in ("src", "scripts", "tests"):
        names.update(
            str(path.relative_to(root)) for path in (root / folder).glob("*.py")
        )
    for pattern in ("*.py", "*.json", "*.txt"):
        names.update(
            str(path.relative_to(root)) for path in (root / "vendor").glob(pattern)
        )
    names.update(
        str(path.relative_to(root)) for path in (root / "inputs").glob("*.json")
    )
    exact(read(root / "scientific-files.json"), sorted(names))
    assert sorted(value["files"]) == sorted(names)
    assert (
        subprocess.check_output(["git", "show", "HEAD:freeze.json"], cwd=root)
        == (root / "freeze.json").read_bytes()
    )
    assert value["files"] and all(
        type(v) is str and len(v) == 64 for v in value["files"].values()
    )
    for name, expected in value["files"].items():
        path = root / name
        assert (
            not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and not path.is_symlink()
        )
        assert sha(path) == expected
        assert (
            subprocess.check_output(
                ["git", "show", value["input_commit"] + ":" + name], cwd=root
            )
            == path.read_bytes()
        )
    return sha(root / "freeze.json")


def bindings(root):
    return {
        "freeze_sha256": seal(root),
        "requests_sha256": sha(root / "inputs/requests.json"),
        "model_sha256": sha(root / "inputs/model.json"),
        "runtime_sha256": sha(root / "inputs/runtime.json"),
    }


def json_lines(path):
    text = path.read_text()
    assert text.endswith("\n") and text.strip()
    assert all(line.strip() for line in text.splitlines())
    return [
        json.loads(line, object_pairs_hook=unique, parse_constant=reject)
        for line in text.splitlines()
    ]


def score(row, request, call, bound):
    """Validate the recorded selected logits and available full-vocabulary diagnostics.

    The full vocabulary vector is not saved. Its normalizer cannot be independently
    reconstructed; the fixed native rechecks provide the separate measurement check.
    """
    assert set(row) == FIELDS
    for key in (
        "tokens",
        "native_call",
        "observed_calls",
        "vocabulary_size",
        "full_vocabulary_argmax",
    ):
        integer(row[key])
    exact(row["tokens"], request["tokens"])
    exact(row["native_call"], call)
    exact(row["observed_calls"], call)
    exact(row["actual_shape"], [1, request["tokens"]])
    exact(row["actual_input_ids"], request["input_ids"])
    assert (
        row["observed_input_sha256"]
        == request["input_sha256"]
        == digest(row["actual_input_ids"])
    )
    assert row["mask"] == "singleton all-one" and row["use_cache"] is False
    assert (
        row["runtime_sha256"] == bound["runtime_sha256"]
        and row["model_sha256"] == bound["model_sha256"]
    )
    assert row["vocabulary_size"] == 151936
    assert 0 <= row["full_vocabulary_argmax"] < row["vocabulary_size"]
    finite(row["elapsed_ms"], 0)
    logits = row["logits"]
    assert type(logits) is list and len(logits) == 4
    for value in logits:
        finite(value)
    for name in (
        "full_logsumexp",
        "full_vocabulary_maximum",
        "option_probability_mass",
    ):
        finite(row[name])
    maximum = row["full_vocabulary_maximum"]
    normalizer = row["full_logsumexp"]
    assert maximum >= max(logits)
    assert maximum <= normalizer <= maximum + math.log(151936) + 1e-12
    mass = math.fsum(math.exp(value - normalizer) for value in logits)
    assert 0 <= row["option_probability_mass"] <= 1 + 1e-12
    assert abs(row["option_probability_mass"] - mass) <= 1e-12 + abs(mass) * 1e-12
    exact(
        row["full_maximum_is_option"], row["full_vocabulary_argmax"] in (32, 33, 34, 35)
    )
    if row["full_maximum_is_option"]:
        assert logits[row["full_vocabulary_argmax"] - 32] == maximum


def validate_bank(root, phase):
    root = Path(root)
    assert phase in TOTAL
    bound = bindings(root)
    folder = root / "results" / phase
    bank = read(folder / "bank.json")
    exact(set(bank), {"complete", "split", "bindings", "logical_requests", "files"})
    assert bank["complete"] is True and bank["split"] == phase
    exact(bank["bindings"], bound)
    exact(bank["logical_requests"], TOTAL[phase])
    names = ("started.json", "native.jsonl", "attempt.json", "complete.json")
    exact(
        bank["files"], {f"results/{phase}/{name}": sha(folder / name) for name in names}
    )
    assert not (folder / "cleanup-error.json").exists()
    started = read(folder / "started.json")
    assert set(started) == {
        "utc",
        "split",
        "pid",
        "bindings",
        "reserved_gate",
        "logical_requests",
    }
    assert type(started["utc"]) is str and started["utc"] and started["split"] == phase
    integer(started["pid"], 1)
    exact(started["bindings"], bound)
    exact(started["logical_requests"], TOTAL[phase])
    if phase == "development":
        assert started["reserved_gate"] is None
    else:
        check_gate(root, started["reserved_gate"])
    for name in ("attempt.json", "complete.json"):
        value = read(folder / name)
        assert set(value) == {
            "split",
            "bindings",
            "completed",
            "attempted_calls",
            "observed_calls",
            "failure",
            "shared_machine_seconds",
        }
        assert value["split"] == phase and value["failure"] is None
        exact(value["bindings"], bound)
        for key in ("completed", "attempted_calls", "observed_calls"):
            exact(value[key], TOTAL[phase])
        finite(value["shared_machine_seconds"], 0)
    requests = [r for r in read(root / "inputs/requests.json") if r["split"] == phase]
    assert len(requests) == TOTAL[phase]
    records = json_lines(folder / "native.jsonl")
    assert len(records) == len(requests) * 2
    measurements = []
    for index, request in enumerate(requests, 1):
        begin, row = records[2 * index - 2 : 2 * index]
        meta = {key: request[key] for key in META - {"freeze_sha256"}}
        meta["freeze_sha256"] = bound["freeze_sha256"]
        assert set(begin) == META | {"event", "utc"}
        exact({key: begin[key] for key in META}, meta)
        assert (
            begin["event"] == "started" and type(begin["utc"]) is str and begin["utc"]
        )
        assert set(row) == META | FIELDS | {"event", "status"}
        exact({key: row[key] for key in META}, meta)
        assert row["event"] == "finished" and row["status"] == "ok"
        score({key: row[key] for key in FIELDS}, request, index, bound)
        measurements.append(row)
    return measurements


def repeat_compare(original, measured):
    for key in (
        "actual_input_ids",
        "observed_input_sha256",
        "actual_shape",
        "tokens",
        "runtime_sha256",
        "model_sha256",
        "mask",
        "use_cache",
    ):
        exact(measured[key], original[key])
    assert all(
        abs(a - b) <= 1e-4
        for a, b in zip(original["logits"], measured["logits"], strict=True)
    )
    left = scalar.probabilities(original["logits"])[0]
    right = scalar.probabilities(measured["logits"])[0]
    assert all(
        abs(a - b) <= 1e-6 and round(a, 6) == round(b, 6)
        for a, b in zip(left, right, strict=True)
    )
    assert min(range(4), key=lambda i: (-left[i], i)) == min(
        range(4), key=lambda i: (-right[i], i)
    )


def validate_preflight(root):
    from scripts.check_intervention_inputs import load_tokenizer, request_rows

    proof = read(root / "inputs/native-preflight.json")
    assert set(proof) == {
        "passed",
        "scientific_files",
        "production_calls",
        "independent_calls",
        "corpus_calls",
        "records",
        "failure",
        "cleanup_failure",
        "shared_machine_seconds",
        "semantic_expectations",
        "semantic_expectations_used_for_pass",
    }
    assert (
        proof["passed"] is True
        and proof["failure"] is None
        and proof["cleanup_failure"] is None
    )
    exact(proof["production_calls"], 2)
    exact(proof["independent_calls"], 2)
    exact(proof["corpus_calls"], 0)
    exact(proof["semantic_expectations"], [1, 1])
    assert proof["semantic_expectations_used_for_pass"] is False
    finite(proof["shared_machine_seconds"], 0)
    exact(
        proof["scientific_files"],
        {
            name: sha(root / name)
            for name in (
                "src/catalogs.py",
                "src/native.py",
                "src/requests.py",
                "scripts/check_intervention_inputs.py",
                "scripts/native_audit.py",
                "scripts/preflight.py",
            )
        },
    )
    assert len(proof["records"]) == 2
    encoder = load_tokenizer(root)
    bound = {
        "runtime_sha256": sha(root / "inputs/runtime.json"),
        "model_sha256": sha(root / "inputs/model.json"),
    }
    for i, names in enumerate(
        [
            ("circle", "triangle", "square", "pentagon"),
            ("red", "blue", "green", "yellow"),
        ],
        1,
    ):
        case = {
            "id": f"fixture-{i}",
            "world": f"authored-{i}",
            "split": "authored",
            "task": "fixed_fact",
            "domain": "unrelated_fixture",
            "profile_id": "fixture",
            "catalog": [
                {
                    "id": name,
                    "code": str(10 + j),
                    "theme": "fixture",
                    "duration": "short",
                }
                for j, name in enumerate(names)
            ],
            "fields": [],
            "allowed_fields": [],
            "question": "Which item has code 11?",
            "choices": list(names),
        }
        row = proof["records"][i - 1]
        exact(row["case"], case)
        request = next(
            r
            for r in request_rows(
                [case], encoder, read(root / "inputs/model.json")["system_prompt"]
            )
            if r["key"] == f"fixture-{i}/no_memory/0"
        )
        exact(row["request"], request)
        exact(row["independent_request"], request)
        assert row["status"] == "measured" and row["comparison"] == "passed"
        for name in ["production", "independent"]:
            score(row[name], request, i, bound)
        repeat_compare(row["production"], row["independent"])
    return True


def validate_repeat(root, phase, measurements):
    folder = root / f"results/{phase}"
    report = read(folder / "native-recheck.json")
    plan = [r for r in read(root / "inputs/native-plan.json") if r["split"] == phase]
    bound = {
        "freeze_sha256": seal(root),
        "plan_sha256": sha(root / "inputs/native-plan.json"),
        "bank_sha256": sha(folder / "bank.json"),
        "requests_sha256": sha(root / "inputs/requests.json"),
        "model_sha256": sha(root / "inputs/model.json"),
        "runtime_sha256": sha(root / "inputs/runtime.json"),
        "checker_sha256": sha(root / "scripts/native_audit.py"),
    }
    assert set(report) == {
        "passed",
        "split",
        "bindings",
        "planned_keys",
        "records",
        "failure",
        "attempted_calls",
        "observed_calls",
        "shared_machine_seconds",
        "files",
    }
    assert (
        report["passed"] is True
        and report["split"] == phase
        and report["failure"] is None
    )
    exact(report["bindings"], bound)
    exact(report["planned_keys"], [r["key"] for r in plan])
    for key in ("attempted_calls", "observed_calls"):
        exact(report[key], 2)
    finite(report["shared_machine_seconds"], 0)
    assert not (folder / "native-recheck-cleanup-error.json").exists()
    exact(
        report["files"],
        {
            name: sha(folder / name)
            for name in ("native-recheck-started.json", "native-recheck.jsonl")
        },
    )
    exact(
        read(folder / "native-recheck-started.json"),
        {"split": phase, "bindings": bound, "planned_keys": [r["key"] for r in plan]},
    )
    trace = json_lines(folder / "native-recheck.jsonl")
    assert len(trace) == 6 and len(report["records"]) == len(plan) == 2
    requests = {r["key"]: r for r in read(root / "inputs/requests.json")}
    originals = {r["key"]: r for r in measurements}
    for index, item in enumerate(plan, 1):
        request = requests[item["key"]]
        assert item["input_sha256"] == request["input_sha256"]
        initial, measured, final = trace[(index - 1) * 3 : index * 3]
        exact(
            initial,
            {
                "key": item["key"],
                "input_sha256": item["input_sha256"],
                "status": "started",
            },
        )
        assert set(measured) == {
            "key",
            "input_sha256",
            "status",
            "request",
            "original",
            "measured",
        }
        assert measured["status"] == "measured; comparison pending"
        exact(measured["key"], item["key"])
        exact(measured["input_sha256"], item["input_sha256"])
        exact(measured["request"], request)
        exact(measured["original"], originals[item["key"]])
        score(measured["measured"], request, index, bound)
        repeat_compare(originals[item["key"]], measured["measured"])
        exact(
            final,
            {
                **measured,
                "status": "passed",
                "attempted_calls": index,
                "observed_calls": index,
            },
        )
        exact(report["records"][index - 1], final)
    return True


def check_gate(root, gate):
    path = root / "results/development/gate.json"
    assert set(gate) == {"path", "sha256", "bindings", "committed_head"}
    assert gate["path"] == "results/development/gate.json" and gate["sha256"] == sha(
        path
    )
    commit = gate["committed_head"]
    assert type(commit) is str and len(commit) == 40
    expected = read(path)
    exact(
        expected,
        {
            "passed": True,
            "split": "development",
            "freeze_sha256": seal(root),
            "bindings": {
                "results/development/" + name: sha(root / "results/development" / name)
                for name in GATE_NAMES
            },
        },
    )
    exact(gate["bindings"], expected["bindings"])
    for name in ["results/development/gate.json", *expected["bindings"]]:
        assert (
            subprocess.check_output(["git", "show", commit + ":" + name], cwd=root)
            == (root / name).read_bytes()
        )


def computation(root, phase, records, choice):
    cases = [r for r in read(root / "inputs/service.json") if r["split"] == phase]
    labels = [r for r in read(root / "inputs/evaluator.json") if r["split"] == phase]
    exact(
        choice,
        {
            "fit": False,
            "methods": scalar.METHODS,
            "recipe": "Frozen permission rules; no development choice",
            "protocol_sha256": sha(root / "PROTOCOL.md"),
        },
    )
    rows = scalar.evaluate(cases, records)
    scalar.check_predictions(read(root / f"results/{phase}/decisions.json"), rows)
    summary = scalar.summarize(rows, labels)
    scalar.identical(read(root / f"results/{phase}/summary.json"), summary)
    return summary


def validate_phase(root, phase, require_choice=True, reconstruct=True):
    root = Path(root)
    assert phase in TOTAL and type(require_choice) is bool
    frozen = seal(root)
    if reconstruct:
        inputs = inspect(root)
        assert inputs["model_calls"] == 0
        validate_preflight(root)
    records = validate_bank(root, phase)
    validate_repeat(root, phase, records)
    names = [
        "started.json",
        "native.jsonl",
        "attempt.json",
        "complete.json",
        "bank.json",
        "native-recheck-started.json",
        "native-recheck.jsonl",
        "native-recheck.json",
    ]
    if require_choice:
        choice = read(root / "results/development/choice.json")
        computation(root, phase, records, choice)
        names += ["decisions.json", "summary.json"]
        if phase == "development":
            names += ["choice.json"]
    return {
        "passed": True,
        "split": phase,
        "freeze_sha256": frozen,
        "logical_native_calls": TOTAL[phase],
        "fixed_validation_calls": 2,
        "cases": TOTAL[phase] // 24,
        "methods": 6,
        "controls": 5,
        "choice_checked": require_choice,
        "bindings": {
            f"results/{phase}/{name}": sha(root / "results" / phase / name)
            for name in names
        },
        "input_manifest_sha256": sha(root / "inputs/manifest.json"),
        "checker_sha256": sha(root / "scripts/check_results.py"),
        "scalar_checker_sha256": sha(root / "scripts/check_intervention_math.py"),
        "scope": "All saved scalar decisions and recorded receipts checked; full vocabulary is not saved; two fixed native measurements checked separately",
    }


def validate_final(root):
    root = Path(root)
    frozen = seal(root)
    all_records = []
    for phase in TOTAL:
        exact(
            validate_phase(root, phase), read(root / f"results/{phase}/validation.json")
        )
        all_records.extend(validate_bank(root, phase))
    development = read(root / "results/development/summary.json")
    reserved = read(root / "results/reserved/summary.json")
    expected = scalar.primary(
        development, reserved, read(root / "inputs/bootstrap.json"), True
    )
    scalar.identical(read(root / "results/primary.json"), expected)
    scalar.identical(
        read(root / "results/cost.json"),
        {
            "logical_study_calls": 4608,
            "observed_study_forwards": 4608,
            "study_input_tokens": sum(row["tokens"] for row in all_records),
            "shared_machine_native_ms": math.fsum(
                row["elapsed_ms"] for row in all_records
            ),
            "fixed_validation_calls": 4,
            "authored_preflight_calls": 4,
            "calls_per_case_method": 4,
            "scope": "Repeated logical prompts retained; descriptive shared-machine costs, no deployment speedup claim",
        },
    )
    return {
        "passed": True,
        "freeze_sha256": frozen,
        "logical_study_calls": 4608,
        "fixed_validation_calls": 4,
        "authored_preflight_calls": 4,
        "policy_cases": 1152,
        "primary_status": expected["status"],
        "bindings": {
            name: sha(root / name)
            for name in (
                "results/primary.json",
                "results/cost.json",
                "results/development/validation.json",
                "results/reserved/validation.json",
                "results/development/gate.json",
            )
        },
        "checker_sha256": sha(root / "scripts/check_results.py"),
        "scalar_checker_sha256": sha(root / "scripts/check_intervention_math.py"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=list(TOTAL))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate_phase(ROOT, args.split)
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(text)
    print(text)
