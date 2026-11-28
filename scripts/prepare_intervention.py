"""Write owned inputs and token identities before model inference."""

from pathlib import Path

import numpy as np

from src.catalogs import census, digest
from src.evidence import read, write_new
from src.requests import prepare, tokenizer


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    names = [
        "service.json",
        "evaluator.json",
        "requests.json",
        "native-plan.json",
        "bootstrap.json",
        "manifest.json",
    ]
    if any((ROOT / "inputs" / name).exists() for name in names):
        raise FileExistsError("Prepared intervention evidence already exists")
    cases, labels = census()
    assert len(cases) == len(labels) == 192
    requests = prepare(
        cases, tokenizer(ROOT), read(ROOT / "inputs/model.json")["system_prompt"]
    )
    assert len(requests) == 4608
    plan = []
    for split in ("development", "reserved"):
        unique = {}
        for row in sorted(requests, key=lambda r: r["key"]):
            if row["split"] == split:
                unique.setdefault(row["input_sha256"], row)
        for identity in sorted(unique)[:2]:
            row = unique[identity]
            plan.append({"split": split, "key": row["key"], "input_sha256": identity})
    bootstrap = {
        "seed": 20261128,
        "rng": "NumPy PCG64",
        "worlds": [f"W{i:02d}" for i in range(9, 25)],
        "indices": np.random.Generator(np.random.PCG64(20261128))
        .integers(0, 16, (2000, 16))
        .tolist(),
    }
    values = [cases, labels, requests, plan, bootstrap]
    for name, value in zip(names[:5], values, strict=True):
        write_new(ROOT / "inputs" / name, value)
    manifest = {
        "cases": 192,
        "worlds": 24,
        "development_calls": 1536,
        "reserved_calls": 3072,
        "logical_calls": len(requests),
        "distinct_prefixes": len({r["input_sha256"] for r in requests}),
        "maximum_tokens": max(r["tokens"] for r in requests),
        "model_calls": 0,
        "inputs": {
            name: digest(value) for name, value in zip(names[:5], values, strict=True)
        },
    }
    write_new(ROOT / "inputs/manifest.json", manifest)
    print(manifest)
