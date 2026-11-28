"""Prepare the reviewed scientific inventory, then seal its committed bytes."""

import argparse
from pathlib import Path
import subprocess

from src.evidence import read, sha, write_new


ROOT = Path(__file__).resolve().parents[1]


def inventory(root):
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
    assert all(
        not Path(name).is_absolute() and ".." not in Path(name).parts for name in names
    )
    return sorted(names)


def no_outputs(root):
    if any(
        (root / "results" / name).exists()
        for name in ("development", "reserved", "primary.json", "validation.json")
    ):
        raise FileExistsError(
            "Corpus attempts or outcomes exist; this is no longer a prospective seal"
        )
    if (root / "freeze.json").exists():
        raise FileExistsError("A scientific seal already exists")


def prepare(root):
    root = Path(root)
    no_outputs(root)
    names = inventory(root)
    for name in names:
        if name != "scientific-files.json":
            assert (root / name).is_file() and not (root / name).is_symlink()
    write_new(root / "scientific-files.json", names)
    return names


def seal(root):
    root = Path(root)
    no_outputs(root)
    names = read(root / "scientific-files.json")
    assert names == inventory(root)
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    for name in names:
        assert not (root / name).is_symlink()
        assert (
            subprocess.check_output(["git", "show", head + ":" + name], cwd=root)
            == (root / name).read_bytes()
        )
    write_new(
        root / "freeze.json",
        {
            "state": "prospective; zero corpus model calls",
            "input_commit": head,
            "files": {name: sha(root / name) for name in names},
        },
    )
    return sha(root / "freeze.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "seal"))
    args = parser.parse_args()
    print(prepare(ROOT) if args.action == "inventory" else seal(ROOT))
