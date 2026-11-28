"""Four unrelated authored adapter calls, retained before any comparison."""

import json
import os
from pathlib import Path
import time

from scripts.native_audit import IndependentModel, compare
from src.evidence import diagnostic, read, sha, write_new
from src.native import Model
from src.requests import prepare, tokenizer


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "src/catalogs.py",
    "src/native.py",
    "src/requests.py",
    "scripts/check_intervention_inputs.py",
    "scripts/native_audit.py",
    "scripts/preflight.py",
)


def fixtures():
    cases = []
    for i, names in enumerate(
        [
            ("circle", "triangle", "square", "pentagon"),
            ("red", "blue", "green", "yellow"),
        ],
        1,
    ):
        cases.append(
            {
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
        )
    return cases


def run():
    folder = ROOT / "analysis/native-preflight-1"
    if (ROOT / "inputs/native-preflight.json").exists():
        raise FileExistsError("A passing authored preflight already exists")
    folder.mkdir(exist_ok=False)
    bound = {name: sha(ROOT / name) for name in FILES}
    write_new(
        folder / "started.json",
        {
            "scientific_files": bound,
            "model_sha256": sha(ROOT / "inputs/model.json"),
            "runtime_sha256": sha(ROOT / "inputs/runtime.json"),
            "corpus_calls": 0,
        },
    )
    records, failure = [], None
    model = None
    production_calls = independent_calls = 0
    began = time.perf_counter()

    def emit(stream, value):
        stream.write(json.dumps(diagnostic(value), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

    try:
        encoder = tokenizer(ROOT)
        system = read(ROOT / "inputs/model.json")["system_prompt"]
        model = Model(ROOT)
        with (folder / "production.jsonl").open("x", buffering=1) as stream:
            for case in fixtures():
                request = next(
                    r
                    for r in prepare([case], encoder, system)
                    if r["key"] == case["id"] + "/no_memory/0"
                )
                row = {"case": case, "request": request, "status": "started"}
                records.append(row)
                emit(stream, row)
                try:
                    row.update(production=model.score(request), status="measured")
                except BaseException as error:
                    row.update(
                        status="failed",
                        type=type(error).__name__,
                        message=str(error),
                        last_native_attempt=diagnostic(model.last_attempt),
                    )
                    raise
                finally:
                    production_calls = model.calls
                    emit(stream, row)
        model.close()
        model = None
        model = IndependentModel(ROOT)
        with (folder / "independent.jsonl").open("x", buffering=1) as stream:
            for row in records:
                emit(stream, {"key": row["request"]["key"], "status": "started"})
                try:
                    request, actual = model.measure(row["case"], row["request"]["key"])
                    row.update(
                        independent_request=request,
                        independent=actual,
                        comparison="pending",
                    )
                    emit(stream, row)
                    assert request == row["request"]
                    compare(row["production"], actual)
                    row["comparison"] = "passed"
                except BaseException as error:
                    row.update(
                        comparison="failed",
                        type=type(error).__name__,
                        message=str(error),
                        last_native_attempt=diagnostic(model.last_attempt),
                    )
                    raise
                finally:
                    independent_calls = model.calls
                    emit(stream, row)
        assert production_calls == independent_calls == 2
        assert {name: sha(ROOT / name) for name in FILES} == bound
    except BaseException as error:
        failure = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        close_failure = None
        if model:
            try:
                model.close()
            except BaseException as error:
                close_failure = {"type": type(error).__name__, "message": str(error)}
        proof = {
            "passed": failure is None and close_failure is None,
            "scientific_files": bound,
            "production_calls": production_calls,
            "independent_calls": independent_calls,
            "corpus_calls": 0,
            "records": records,
            "failure": failure,
            "cleanup_failure": close_failure,
            "shared_machine_seconds": time.perf_counter() - began,
            "semantic_expectations": [1, 1],
            "semantic_expectations_used_for_pass": False,
        }
        write_new(folder / "report.json", diagnostic(proof))
        if proof["passed"]:
            write_new(ROOT / "inputs/native-preflight.json", proof)
        if close_failure:
            raise RuntimeError("Native cleanup failed; retained in report")
    return proof


if __name__ == "__main__":
    proof = run()
    print(
        {
            name: proof[name]
            for name in (
                "passed",
                "production_calls",
                "independent_calls",
                "corpus_calls",
            )
        }
    )
