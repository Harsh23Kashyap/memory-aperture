"""Authored mock-receipt integration; these tests make zero model forwards."""

import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts import analyze, recheck, run, seal
from scripts.check_results import validate_final
from src.evidence import read, sha


ROOT = Path(__file__).resolve().parents[1]


class MockModel:
    def __init__(self, root):
        self.root = Path(root)
        self.calls = self.observed = 0
        self.last_attempt = None
        self.requests = {r["key"]: r for r in read(self.root / "inputs/requests.json")}

    def score(self, request):
        self.calls += 1
        self.observed += 1
        self.last_attempt = {"authored_mock": True}
        return {
            "logits": [0.0] * 4,
            "tokens": request["tokens"],
            "native_call": self.calls,
            "observed_calls": self.observed,
            "actual_shape": [1, request["tokens"]],
            "actual_input_ids": request["input_ids"],
            "observed_input_sha256": request["input_sha256"],
            "mask": "singleton all-one",
            "use_cache": False,
            "runtime_sha256": sha(self.root / "inputs/runtime.json"),
            "model_sha256": sha(self.root / "inputs/model.json"),
            "elapsed_ms": 0.0,
            "vocabulary_size": 151936,
            "full_logsumexp": math.log(151936),
            "full_vocabulary_argmax": 0,
            "full_vocabulary_maximum": 0.0,
            "option_probability_mass": 4 / 151936,
            "full_maximum_is_option": False,
        }

    def measure(self, case, key):
        request = self.requests[key]
        return request, self.score(request)

    def close(self):
        pass


def git(root, *arguments):
    return subprocess.check_output(
        ["git", *arguments], cwd=root, stderr=subprocess.STDOUT
    )


class PipelineTests(unittest.TestCase):
    def test_full_mock_pipeline_requires_committed_gate_and_preserves_numerical_failure(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for directory in ["src", "scripts", "tests", "inputs"]:
                (root / directory).mkdir()
                for source in (ROOT / directory).glob("*"):
                    if source.is_file() and source.suffix in [".py", ".json"]:
                        shutil.copyfile(source, root / directory / source.name)
            for name in [
                "PROTOCOL.md",
                "SOURCE_COVERAGE.md",
                "INTERVENTION_EXECUTION.md",
                "requirements.lock",
            ]:
                shutil.copyfile(ROOT / name, root / name)
            (root / "results").mkdir()
            shutil.copyfile(
                ROOT / "results/released-replay-summary.json",
                root / "results/released-replay-summary.json",
            )
            git(root, "init", "-q")
            git(root, "config", "user.name", "Authored test fixture")
            git(root, "config", "user.email", "fixture@example.invalid")
            seal.prepare(root)
            git(root, "add", ".")
            git(root, "commit", "-qm", "Authored mock inputs")
            seal.seal(root)
            git(root, "add", "freeze.json")
            git(root, "commit", "-qm", "Authored mock seal")
            run.perform(root, "development", model_factory=MockModel)
            recheck.perform(root, "development", model_factory=MockModel)
            analyze.stage(root, "development")
            with self.assertRaises(ValueError):
                run.perform(root, "reserved", model_factory=MockModel)
            self.assertFalse((root / "results/reserved").exists())
            git(root, "add", "results/development")
            git(root, "commit", "-qm", "Authored mock development gate")
            choice = root / "results/development/choice.json"
            original = choice.read_bytes()
            choice.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                run.perform(root, "reserved", model_factory=MockModel)
            self.assertFalse((root / "results/reserved").exists())
            choice.write_bytes(original)
            run.perform(root, "reserved", model_factory=MockModel)
            recheck.perform(root, "reserved", model_factory=MockModel)
            analyze.stage(root, "reserved")
            proof = analyze.final(root)
            self.assertEqual(proof, validate_final(root))
            self.assertEqual(proof["logical_study_calls"], 4608)
            self.assertEqual(proof["primary_status"], "missed")
            self.assertFalse(
                read(root / "results/primary.json")["model_signal_floor_passed"]
            )
            with self.assertRaises(FileExistsError):
                run.perform(root, "reserved", model_factory=MockModel)


if __name__ == "__main__":
    unittest.main()
