"""Repeat the two prospectively fixed inputs; retain measurements before comparing."""

import argparse
import json
import os
from pathlib import Path
import time

from scripts.native_audit import IndependentModel, compare
from scripts.run import verify_freeze
from src.evidence import diagnostic, read, sha, write_new


ROOT = Path(__file__).resolve().parents[1]


def identities(root, phase):
    return {
        "freeze_sha256": sha(root / "freeze.json"),
        "plan_sha256": sha(root / "inputs/native-plan.json"),
        "bank_sha256": sha(root / f"results/{phase}/bank.json"),
        "requests_sha256": sha(root / "inputs/requests.json"),
        "model_sha256": sha(root / "inputs/model.json"),
        "runtime_sha256": sha(root / "inputs/runtime.json"),
        "checker_sha256": sha(root / "scripts/native_audit.py"),
    }


def perform(root, phase, model_factory=IndependentModel):
    root = Path(root)
    assert phase in ("development", "reserved")
    frozen = verify_freeze(root)
    from scripts.check_results import validate_bank

    measured = validate_bank(root, phase)
    originals = {row["key"]: row for row in measured}
    planned = [r for r in read(root / "inputs/native-plan.json") if r["split"] == phase]
    assert len(planned) == 2
    folder = root / f"results/{phase}"
    paths = [
        folder / ("native-recheck" + suffix)
        for suffix in ("-started.json", ".jsonl", ".json")
    ]
    if any(path.exists() for path in paths):
        raise FileExistsError("A fixed native recheck attempt already exists")
    bound = identities(root, phase)
    assert bound["freeze_sha256"] == frozen
    write_new(
        paths[0],
        {
            "split": phase,
            "bindings": bound,
            "planned_keys": [r["key"] for r in planned],
        },
    )
    cases = {r["id"]: r for r in read(root / "inputs/service.json")}
    model = None
    failure = None
    records = []
    started = time.perf_counter()
    try:
        model = model_factory(root)
        with paths[1].open("x", buffering=1) as stream:
            for item in planned:
                row = {
                    "key": item["key"],
                    "input_sha256": item["input_sha256"],
                    "status": "started",
                }
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                call_start = time.perf_counter()
                try:
                    request, actual = model.measure(
                        cases[originals[item["key"]]["case_id"]], item["key"]
                    )
                    row.update(
                        request=request,
                        original=originals[item["key"]],
                        measured=actual,
                        status="measured; comparison pending",
                    )
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    assert request["input_sha256"] == item["input_sha256"]
                    compare(row["original"], actual)
                    row["status"] = "passed"
                except BaseException as error:
                    row.update(
                        status="failed",
                        error_type=type(error).__name__,
                        error=str(error),
                        last_native_attempt=diagnostic(model.last_attempt),
                        elapsed_ms=(time.perf_counter() - call_start) * 1000,
                    )
                    raise
                finally:
                    row.update(
                        attempted_calls=model.calls, observed_calls=model.observed
                    )
                    records.append(row)
                    stream.write(json.dumps(diagnostic(row), allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
        assert model.calls == model.observed == 2
        assert identities(root, phase) == bound and verify_freeze(root) == frozen
    except BaseException as error:
        failure = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        write_new(
            paths[2],
            diagnostic(
                {
                    "passed": failure is None,
                    "split": phase,
                    "bindings": bound,
                    "planned_keys": [r["key"] for r in planned],
                    "records": records,
                    "failure": failure,
                    "attempted_calls": model.calls if model else 0,
                    "observed_calls": model.observed if model else 0,
                    "shared_machine_seconds": time.perf_counter() - started,
                    "files": {
                        path.name: sha(path) for path in paths[:2] if path.exists()
                    },
                }
            ),
        )
        if model:
            try:
                model.close()
            except BaseException as error:
                write_new(
                    folder / "native-recheck-cleanup-error.json",
                    {"type": type(error).__name__, "message": str(error)},
                )
                raise
    return read(paths[2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "reserved"))
    args = parser.parse_args()
    perform(ROOT, args.split)
