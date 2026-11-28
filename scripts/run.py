"""One immutable native stage; reserved inference requires the committed dev gate."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

from src.evidence import diagnostic, read, sha, write_new
from src.native import Model


ROOT = Path(__file__).resolve().parents[1]
PHASES = {"development": 1536, "reserved": 3072}
PREFLIGHT_FILES = {
    "src/native.py",
    "src/requests.py",
    "scripts/native_audit.py",
    "scripts/check_intervention_inputs.py",
    "src/catalogs.py",
    "scripts/preflight.py",
}
GATE_PATHS = (
    "results/development/started.json",
    "results/development/native.jsonl",
    "results/development/complete.json",
    "results/development/bank.json",
    "results/development/native-recheck.json",
    "results/development/choice.json",
    "results/development/validation.json",
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def committed(root, name, revision="HEAD"):
    try:
        return subprocess.check_output(
            ["git", "show", f"{revision}:{name}"], cwd=root, stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(
            "Required evidence is absent from the committed revision: " + name
        ) from error


def verify_freeze(root):
    root = Path(root)
    frozen = read(root / "freeze.json")
    if frozen["state"] != "prospective; zero corpus model calls":
        raise ValueError("Unexpected scientific seal state")
    from scripts.seal import inventory

    names = read(root / "scientific-files.json")
    if names != inventory(root) or sorted(frozen["files"]) != names:
        raise ValueError("The complete scientific inventory changed")
    if committed(root, "freeze.json") != (root / "freeze.json").read_bytes():
        raise ValueError("The current scientific seal is not committed")
    for name, expected in frozen["files"].items():
        path = root / name
        if Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink():
            raise ValueError("Unsafe scientific seal path")
        if (
            sha(path) != expected
            or committed(root, name, frozen["input_commit"]) != path.read_bytes()
        ):
            raise ValueError("A frozen scientific input changed: " + name)
    return sha(root / "freeze.json")


def reserved_gate(root, frozen_sha):
    name = "results/development/gate.json"
    gate = read(root / name)
    if (
        gate["passed"] is not True
        or gate["split"] != "development"
        or gate["freeze_sha256"] != frozen_sha
    ):
        raise ValueError("Development gate does not bind the current study")
    if set(gate["bindings"]) != set(GATE_PATHS):
        raise ValueError("Incomplete development gate evidence")
    for item, expected in gate["bindings"].items():
        if (
            sha(root / item) != expected
            or committed(root, item) != (root / item).read_bytes()
        ):
            raise ValueError("Development gate evidence is changed or uncommitted")
    if committed(root, name) != (root / name).read_bytes():
        raise ValueError("The development gate must precede reserved inference in Git")
    from scripts.check_results import validate_phase

    fresh = validate_phase(root, "development", require_choice=True)
    if fresh != read(root / "results/development/validation.json"):
        raise ValueError(
            "The fresh independent dev recount differs from its committed proof"
        )
    return {
        "path": name,
        "sha256": sha(root / name),
        "bindings": gate["bindings"],
        "committed_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
    }


def perform(root, phase, model_factory=Model):
    root = Path(root)
    if phase not in PHASES:
        raise ValueError("Unknown native stage")
    frozen = verify_freeze(root)
    gate = reserved_gate(root, frozen) if phase == "reserved" else None
    folder = root / "results" / phase
    if folder.exists():
        raise FileExistsError(
            "An earlier native attempt exists; preserve it before any recovery"
        )
    preflight = read(root / "inputs/native-preflight.json")
    if preflight["passed"] is not True or preflight["corpus_calls"] != 0:
        raise ValueError("The exact authored native preflight is required")
    if set(preflight["scientific_files"]) != PREFLIGHT_FILES:
        raise ValueError("The native preflight has incomplete code bindings")
    for name, expected in preflight["scientific_files"].items():
        if sha(root / name) != expected:
            raise ValueError("Authored native fixture code no longer matches")
    all_requests = read(root / "inputs/requests.json")
    requests = [row for row in all_requests if row["split"] == phase]
    if (
        len(requests) != PHASES[phase]
        or len({row["key"] for row in requests}) != PHASES[phase]
    ):
        raise ValueError("The frozen logical request census changed")
    folder.mkdir(parents=True)
    bindings = {
        "freeze_sha256": frozen,
        "requests_sha256": sha(root / "inputs/requests.json"),
        "model_sha256": sha(root / "inputs/model.json"),
        "runtime_sha256": sha(root / "inputs/runtime.json"),
    }
    write_new(
        folder / "started.json",
        {
            "utc": utc(),
            "split": phase,
            "pid": os.getpid(),
            "bindings": bindings,
            "reserved_gate": gate,
            "logical_requests": len(requests),
        },
    )
    model = None
    completed = 0
    failure = None
    started = time.perf_counter()
    try:
        model = model_factory(root)
        with (folder / "native.jsonl").open("x", buffering=1) as stream:
            for request in requests:
                record = {
                    "key": request["key"],
                    "case_id": request["case_id"],
                    "world": request["world"],
                    "split": phase,
                    "method": request["method"],
                    "rotation": request["rotation"],
                    "order": request["order"],
                    "input_sha256": request["input_sha256"],
                    "prefix_sha256": request["prefix_sha256"],
                    "freeze_sha256": frozen,
                }
                stream.write(
                    json.dumps(
                        {**record, "event": "started", "utc": utc()}, allow_nan=False
                    )
                    + "\n"
                )
                stream.flush()
                os.fsync(stream.fileno())
                call_started = time.perf_counter()
                try:
                    record.update(model.score(request), event="finished", status="ok")
                except BaseException as error:
                    record.update(
                        event="finished",
                        status="error",
                        error_type=type(error).__name__,
                        error=str(error),
                        last_native_attempt=diagnostic(model.last_attempt),
                        attempted_calls=model.calls,
                        observed_calls=model.observed,
                        elapsed_ms=(time.perf_counter() - call_started) * 1000,
                    )
                    raise
                finally:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                completed += 1
                if completed % 20 == 0:
                    print(
                        json.dumps(
                            {
                                "split": phase,
                                "completed": completed,
                                "fixed_total": len(requests),
                                "seconds": time.perf_counter() - started,
                            }
                        ),
                        flush=True,
                    )
        if model.calls != model.observed or model.calls != len(requests):
            raise ValueError("Native attempted/observed request count changed")
    except BaseException as error:
        failure = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        attempted = model.calls if model else 0
        observed = model.observed if model else 0
        write_new(
            folder / "attempt.json",
            {
                "split": phase,
                "bindings": bindings,
                "completed": completed,
                "attempted_calls": attempted,
                "observed_calls": observed,
                "failure": failure,
                "shared_machine_seconds": time.perf_counter() - started,
            },
        )
        if model:
            try:
                model.close()
            except BaseException as error:
                write_new(
                    folder / "cleanup-error.json",
                    {
                        "type": type(error).__name__,
                        "message": str(error),
                        "attempted_calls": attempted,
                        "observed_calls": observed,
                    },
                )
                raise
    if verify_freeze(root) != frozen:
        raise ValueError("The scientific seal changed during inference")
    write_new(
        folder / "complete.json",
        {
            "split": phase,
            "bindings": bindings,
            "completed": completed,
            "attempted_calls": attempted,
            "observed_calls": observed,
            "failure": None,
            "shared_machine_seconds": time.perf_counter() - started,
        },
    )
    names = ("started.json", "native.jsonl", "attempt.json", "complete.json")
    write_new(
        folder / "bank.json",
        {
            "complete": True,
            "split": phase,
            "bindings": bindings,
            "logical_requests": completed,
            "files": {f"results/{phase}/{name}": sha(folder / name) for name in names},
        },
    )
    return read(folder / "bank.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=list(PHASES))
    args = parser.parse_args()
    perform(ROOT, args.split)
