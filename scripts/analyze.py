"""Validate each phase and commit its fixed recipe before reserved inference."""

import argparse
import math
from pathlib import Path

from scripts.check_results import validate_phase
from scripts.run import GATE_PATHS, verify_freeze
from src.catalogs import METHODS
from src.evidence import loads, read, sha, write_new
from src.intervention_analysis import decisions, primary, summary


ROOT = Path(__file__).resolve().parents[1]


def records(root, phase):
    values = [
        loads(line)
        for line in (root / f"results/{phase}/native.jsonl").read_text().splitlines()
    ]
    return [row for row in values if row["event"] == "finished"]


def stage(root, phase):
    root = Path(root)
    frozen = verify_freeze(root)
    validate_phase(root, phase, require_choice=False)
    folder = root / "results" / phase
    names = ["decisions.json", "summary.json", "validation.json"]
    if phase == "development":
        names.extend(["choice.json", "gate.json"])
    if any((folder / name).exists() for name in names):
        raise FileExistsError("Phase analysis already exists; retain prior evidence")
    if phase == "development":
        write_new(
            folder / "choice.json",
            {
                "fit": False,
                "methods": list(METHODS),
                "recipe": "Frozen permission rules; no development choice",
                "protocol_sha256": sha(root / "PROTOCOL.md"),
            },
        )
    cases = [r for r in read(root / "inputs/service.json") if r["split"] == phase]
    labels = [r for r in read(root / "inputs/evaluator.json") if r["split"] == phase]
    rows = decisions(cases, records(root, phase))
    write_new(folder / "decisions.json", rows)
    write_new(folder / "summary.json", summary(rows, labels))
    proof = validate_phase(root, phase, require_choice=True)
    write_new(folder / "validation.json", proof)
    if phase == "development":
        write_new(
            folder / "gate.json",
            {
                "passed": True,
                "split": "development",
                "freeze_sha256": frozen,
                "bindings": {name: sha(root / name) for name in GATE_PATHS},
            },
        )
    return proof


def final(root):
    root = Path(root)
    verify_freeze(root)
    for phase in ("development", "reserved"):
        assert validate_phase(root, phase) == read(
            root / f"results/{phase}/validation.json"
        )
    if any(
        (root / "results" / name).exists()
        for name in ("primary.json", "cost.json", "validation.json")
    ):
        raise FileExistsError("Final intervention evidence already exists")
    result = primary(
        read(root / "results/development/summary.json"),
        read(root / "results/reserved/summary.json"),
        read(root / "inputs/bootstrap.json"),
        integrity=True,
    )
    write_new(root / "results/primary.json", result)
    rows = records(root, "development") + records(root, "reserved")
    write_new(
        root / "results/cost.json",
        {
            "logical_study_calls": len(rows),
            "observed_study_forwards": sum(
                read(root / f"results/{p}/complete.json")["observed_calls"]
                for p in ("development", "reserved")
            ),
            "study_input_tokens": sum(row["tokens"] for row in rows),
            "shared_machine_native_ms": math.fsum(row["elapsed_ms"] for row in rows),
            "fixed_validation_calls": 4,
            "authored_preflight_calls": 4,
            "calls_per_case_method": 4,
            "scope": "Repeated logical prompts retained; descriptive shared-machine costs, no deployment speedup claim",
        },
    )
    from scripts.check_results import validate_final

    proof = validate_final(root)
    write_new(root / "results/validation.json", proof)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "reserved", "final"))
    args = parser.parse_args()
    print(final(ROOT) if args.stage == "final" else stage(ROOT, args.stage))
