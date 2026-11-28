"""Verify the committed replay seal and retain each attempt's outcome."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import traceback


ROOT = Path(__file__).resolve().parents[1]


def verify():
    freeze = json.loads((ROOT / "replay-freeze.json").read_text())
    assert (
        subprocess.check_output(["git", "show", "HEAD:replay-freeze.json"], cwd=ROOT)
        == (ROOT / "replay-freeze.json").read_bytes()
    )
    for name, expected in freeze["files"].items():
        path = ROOT / name
        assert (
            not path.is_symlink()
            and ".." not in Path(name).parts
            and not Path(name).is_absolute()
        )
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
        assert (
            subprocess.check_output(
                ["git", "show", freeze["input_commit"] + ":" + name], cwd=ROOT
            )
            == data
        )
    return hashlib.sha256((ROOT / "replay-freeze.json").read_bytes()).hexdigest()


if __name__ == "__main__":
    seal = verify()
    assert not (ROOT / "analysis/released-replay").exists()
    status = ROOT / "analysis/replay-attempt2-status"
    status.mkdir(exist_ok=False)
    (status / "started.json").write_text(
        json.dumps(
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "freeze_sha256": seal,
                "model_calls": 0,
                "outputs_absent": True,
            },
            indent=2,
        )
        + "\n"
    )
    try:
        runpy.run_module("src.replay", run_name="__main__")
        assert verify() == seal
        runpy.run_module("scripts.check_replay", run_name="__main__")
    except BaseException as error:
        (status / "failed.json").write_text(
            json.dumps(
                {
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                },
                indent=2,
            )
            + "\n"
        )
        raise
    (status / "completed.json").write_text(
        json.dumps(
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "freeze_sha256": verify(),
                "independent_recount": "passed",
                "model_calls": 0,
            },
            indent=2,
        )
        + "\n"
    )
