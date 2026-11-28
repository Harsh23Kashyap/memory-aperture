"""Authored receipt failures only: no tokenizer, model load or corpus inference."""

from contextlib import ExitStack
import copy
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_intervention_inputs as inputs
from scripts import check_intervention_math as scalar
from scripts import check_results as audit
from scripts import recheck, run
from src.evidence import read, sha


ROOT = Path(__file__).resolve().parents[1]
PHASE = "development"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


def lines(path, values):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in values))


class AuthoredModel:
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


class Fixture(unittest.TestCase):
    """A temporary authored bank; only the Git seal is substituted in receipt tests."""

    @classmethod
    def setUpClass(cls):
        cls.input_values = {
            name: read(ROOT / f"inputs/{name}.json")
            for name in ("service", "evaluator", "requests", "native-plan")
        }
        cls.requests = [r for r in cls.input_values["requests"] if r["split"] == PHASE]
        assert len(cls.requests) == 1536

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in run.PREFLIGHT_FILES:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        for name in ("service", "evaluator", "native-plan"):
            save(self.root / f"inputs/{name}.json", self.input_values[name])
        save(self.root / "inputs/requests.json", self.requests)
        for name in ("model", "runtime", "native-preflight"):
            shutil.copyfile(
                ROOT / f"inputs/{name}.json", self.root / f"inputs/{name}.json"
            )
        (self.root / "freeze.json").write_text(
            "Authored fixture seal; not a study freeze.\n"
        )
        self.frozen = sha(self.root / "freeze.json")
        self.bound = {
            "freeze_sha256": self.frozen,
            "requests_sha256": sha(self.root / "inputs/requests.json"),
            "model_sha256": sha(self.root / "inputs/model.json"),
            "runtime_sha256": sha(self.root / "inputs/runtime.json"),
        }
        self.folder = self.root / f"results/{PHASE}"

    def patches(self):
        stack = ExitStack()
        stack.enter_context(patch.object(audit, "seal", return_value=self.frozen))
        stack.enter_context(
            patch.object(run, "verify_freeze", return_value=self.frozen)
        )
        stack.enter_context(
            patch.object(recheck, "verify_freeze", return_value=self.frozen)
        )
        return stack

    def bank(self):
        self.folder.mkdir(parents=True)
        save(
            self.folder / "started.json",
            {
                "utc": "authored fixture",
                "split": PHASE,
                "pid": 1,
                "bindings": self.bound,
                "reserved_gate": None,
                "logical_requests": 1536,
            },
        )
        complete = {
            "split": PHASE,
            "bindings": self.bound,
            "completed": 1536,
            "attempted_calls": 1536,
            "observed_calls": 1536,
            "failure": None,
            "shared_machine_seconds": 0.0,
        }
        for name in ("attempt.json", "complete.json"):
            save(self.folder / name, complete)
        model = AuthoredModel(self.root)
        records = []
        for request in self.requests:
            meta = {key: request[key] for key in audit.META - {"freeze_sha256"}}
            meta["freeze_sha256"] = self.frozen
            records.append({**meta, "event": "started", "utc": "authored fixture"})
            records.append(
                {**meta, **model.score(request), "event": "finished", "status": "ok"}
            )
        lines(self.folder / "native.jsonl", records)
        self.refresh_bank()
        return records

    def refresh_bank(self):
        save(
            self.folder / "bank.json",
            {
                "complete": True,
                "split": PHASE,
                "bindings": self.bound,
                "logical_requests": 1536,
                "files": {
                    f"results/{PHASE}/{name}": sha(self.folder / name)
                    for name in (
                        "started.json",
                        "native.jsonl",
                        "attempt.json",
                        "complete.json",
                    )
                },
            },
        )


class InputAndScalarIntegrityTests(Fixture):
    def test_duplicate_json_keys_and_nonfinite_constants_are_rejected(self):
        path = self.root / "duplicate.json"
        for text in ('{"id":"one","id":"two"}', '{"x":NaN}', '{"x":Infinity}'):
            with self.subTest(text=text):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    inputs.read(path)
        path.write_text('{"id":1,"id":2}\n')
        with self.assertRaises(ValueError):
            audit.json_lines(path)

    def test_service_or_gold_mutations_fail_before_tokenizer_loading(self):
        original = self.input_values["service"]
        mutations = {
            "duplicate_id": lambda rows: rows[1].update(id=rows[0]["id"]),
            "catalog_source": lambda rows: rows[0]["catalog"][0].update(code="9999"),
            "question_source": lambda rows: rows[0].update(question="Changed question"),
            "swapped_choices": lambda rows: rows[0]["choices"].reverse(),
            "source_order": lambda rows: rows.reverse(),
            "gold_in_service": lambda rows: rows[0].update(gold_identity=0),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                changed = copy.deepcopy(original)
                mutate(changed)
                save(self.root / "inputs/service.json", changed)
                with patch.object(inputs, "load_tokenizer") as loader:
                    with self.assertRaises(AssertionError):
                        inputs.inspect(self.root)
                    loader.assert_not_called()
        save(self.root / "inputs/service.json", original)
        changed = copy.deepcopy(self.input_values["evaluator"])
        changed[0]["gold_identity"] = (changed[0]["gold_identity"] + 1) % 4
        save(self.root / "inputs/evaluator.json", changed)
        with patch.object(inputs, "load_tokenizer") as loader:
            with self.assertRaises(AssertionError):
                inputs.inspect(self.root)
            loader.assert_not_called()

    def test_omitted_full_guard_duplicate_rotation_and_swapped_order_fail(self):
        case = self.input_values["service"][0]
        records = [
            {
                "case_id": case["id"],
                "method": method,
                "rotation": shift,
                "order": list(range(shift, 4)) + list(range(shift)),
                "logits": [0.0] * 4,
                "status": "ok",
            }
            for method in scalar.METHODS
            for shift in range(4)
        ]
        self.assertEqual(len(scalar.evaluate([case], records)), 1)
        variants = {
            "omitted_full_guard": [r for r in records if r["method"] != "full_guard"],
            "duplicate_rotation": records + [records[0]],
            "swapped_option_order": copy.deepcopy(records),
            "failed_measurement": copy.deepcopy(records),
        }
        variants["swapped_option_order"][0]["order"] = [1, 0, 2, 3]
        variants["failed_measurement"][0]["status"] = "error"
        for name, changed in variants.items():
            with self.subTest(mutation=name), self.assertRaises(AssertionError):
                scalar.evaluate([case], changed)


class ReceiptIntegrityTests(Fixture):
    def test_single_score_rejects_identity_shape_counter_and_numeric_corruption(self):
        request = self.requests[0]
        baseline = AuthoredModel(self.root).score(request)
        audit.score(baseline, request, 1, self.bound)
        replacements = {
            "tokens": True,
            "native_call": 2,
            "observed_calls": 0,
            "actual_shape": [1, request["tokens"] + 1],
            "actual_input_ids": request["input_ids"][:-1],
            "observed_input_sha256": "0" * 64,
            "mask": "not all-one",
            "use_cache": True,
            "runtime_sha256": "0" * 64,
            "model_sha256": "0" * 64,
            "elapsed_ms": -1,
            "vocabulary_size": 151935,
            "full_vocabulary_argmax": 151936,
            "full_logsumexp": -1.0,
            "full_vocabulary_maximum": -1.0,
            "option_probability_mass": 0.5,
            "full_maximum_is_option": True,
            "logits": [float("nan")] * 4,
        }
        for field, value in replacements.items():
            with self.subTest(field=field):
                changed = copy.deepcopy(baseline)
                changed[field] = value
                with self.assertRaises(AssertionError):
                    audit.score(changed, request, 1, self.bound)
        for changed in (
            {**baseline, "unknown": 1},
            {k: v for k, v in baseline.items() if k != "logits"},
        ):
            with self.assertRaises(AssertionError):
                audit.score(changed, request, 1, self.bound)

    def test_rehashed_stream_still_rejects_changed_native_metadata_and_status(self):
        records = self.bank()
        with self.patches():
            self.assertEqual(len(audit.validate_bank(self.root, PHASE)), 1536)
            changes = {
                "key": "changed",
                "case_id": "changed",
                "world": "W99",
                "split": "reserved",
                "method": "full_guard",
                "rotation": 1,
                "order": [1, 0, 2, 3],
                "input_sha256": "0" * 64,
                "prefix_sha256": "0" * 64,
                "freeze_sha256": "0" * 64,
                "event": "started",
                "status": "error",
            }
            for field, value in changes.items():
                with self.subTest(field=field):
                    changed = copy.deepcopy(records)
                    changed[1][field] = value
                    lines(self.folder / "native.jsonl", changed)
                    self.refresh_bank()
                    with self.assertRaises(AssertionError):
                        audit.validate_bank(self.root, PHASE)

    def test_missing_extra_reordered_and_duplicate_events_fail(self):
        records = self.bank()
        variants = {
            "missing": records[:-1],
            "extra": records + [records[-1]],
            "reordered": records[2:4] + records[:2] + records[4:],
            "duplicate": records[:2] + records[:2] + records[4:],
        }
        with self.patches():
            for name, changed in variants.items():
                with self.subTest(mutation=name):
                    lines(self.folder / "native.jsonl", changed)
                    self.refresh_bank()
                    with self.assertRaises(AssertionError):
                        audit.validate_bank(self.root, PHASE)

    def test_stale_hash_and_rehashed_failed_completion_are_rejected(self):
        self.bank()
        path = self.folder / "complete.json"
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with self.patches(), self.assertRaises(AssertionError):
            audit.validate_bank(self.root, PHASE)
        for key, value in {
            "failure": {"type": "RuntimeError", "message": "authored failure"},
            "attempted_calls": 1535,
            "observed_calls": True,
            "shared_machine_seconds": -1,
        }.items():
            with self.subTest(field=key):
                changed = json.loads(original)
                changed[key] = value
                save(path, changed)
                self.refresh_bank()
                with self.patches(), self.assertRaises(AssertionError):
                    audit.validate_bank(self.root, PHASE)


class DurableFailureTests(Fixture):
    def test_run_setup_failure_leaves_zero_count_receipt_and_refuses_overwrite(self):
        def unavailable(root):
            raise RuntimeError("authored setup failure")

        with self.patches(), self.assertRaisesRegex(RuntimeError, "authored setup"):
            run.perform(self.root, PHASE, model_factory=unavailable)
        self.assertTrue((self.folder / "started.json").exists())
        report = read(self.folder / "attempt.json")
        self.assertEqual(report["failure"]["type"], "RuntimeError")
        self.assertEqual(
            [report[k] for k in ("completed", "attempted_calls", "observed_calls")],
            [0, 0, 0],
        )
        self.assertEqual(report["bindings"], self.bound)
        for name in ("native.jsonl", "complete.json", "bank.json"):
            self.assertFalse((self.folder / name).exists())
        before = {p.name: sha(p) for p in self.folder.iterdir()}
        with self.patches(), self.assertRaises(FileExistsError):
            run.perform(self.root, PHASE, model_factory=AuthoredModel)
        self.assertEqual(before, {p.name: sha(p) for p in self.folder.iterdir()})

    def test_run_forward_failure_retains_partial_output_error_and_real_counts(self):
        class FailsSecond(AuthoredModel):
            def score(self, request):
                if self.calls == 0:
                    return super().score(request)
                self.calls += 1
                self.last_attempt = {
                    "actual_input_ids": request["input_ids"],
                    "logits": [float("nan")],
                }
                raise FloatingPointError("authored pre-observer failure")

        with self.patches(), self.assertRaises(FloatingPointError):
            run.perform(self.root, PHASE, model_factory=FailsSecond)
        events = audit.json_lines(self.folder / "native.jsonl")
        self.assertEqual(
            [r["event"] for r in events], ["started", "finished", "started", "finished"]
        )
        self.assertEqual(events[1]["status"], "ok")
        self.assertEqual(events[3]["status"], "error")
        self.assertEqual(events[3]["error_type"], "FloatingPointError")
        self.assertEqual(
            events[3]["last_native_attempt"]["logits"], [{"nonfinite": "nan"}]
        )
        self.assertEqual(
            events[3]["last_native_attempt"]["actual_input_ids"],
            self.requests[1]["input_ids"],
        )
        report = read(self.folder / "attempt.json")
        self.assertEqual(
            [report[k] for k in ("completed", "attempted_calls", "observed_calls")],
            [1, 2, 1],
        )
        self.assertEqual(report["failure"]["type"], "FloatingPointError")
        self.assertFalse((self.folder / "complete.json").exists())
        self.assertFalse((self.folder / "bank.json").exists())

    def test_recheck_setup_failure_preserves_fixed_plan_without_invented_calls(self):
        self.bank()

        def unavailable(root):
            raise OSError("authored independent setup failure")

        with self.patches(), self.assertRaises(OSError):
            recheck.perform(self.root, PHASE, model_factory=unavailable)
        report = read(self.folder / "native-recheck.json")
        started = read(self.folder / "native-recheck-started.json")
        self.assertFalse(report["passed"])
        self.assertEqual(report["failure"]["type"], "OSError")
        self.assertEqual(report["records"], [])
        self.assertEqual((report["attempted_calls"], report["observed_calls"]), (0, 0))
        self.assertEqual(report["planned_keys"], started["planned_keys"])
        self.assertEqual(len(report["planned_keys"]), 2)
        self.assertEqual(report["bindings"], started["bindings"])
        self.assertFalse((self.folder / "native-recheck.jsonl").exists())
        self.assertEqual(
            report["files"],
            {
                "native-recheck-started.json": sha(
                    self.folder / "native-recheck-started.json"
                )
            },
        )

    def test_recheck_mismatch_is_written_before_comparison_and_never_replaced(self):
        self.bank()

        class Mismatch(AuthoredModel):
            def score(self, request):
                row = super().score(request)
                divisor = 151935 + math.e
                row.update(
                    logits=[1.0, 0.0, 0.0, 0.0],
                    full_logsumexp=math.log(divisor),
                    full_vocabulary_argmax=32,
                    full_vocabulary_maximum=1.0,
                    option_probability_mass=(math.e + 3) / divisor,
                    full_maximum_is_option=True,
                )
                return row

        with self.patches(), self.assertRaises(AssertionError):
            recheck.perform(self.root, PHASE, model_factory=Mismatch)
        events = audit.json_lines(self.folder / "native-recheck.jsonl")
        self.assertEqual(
            [r["status"] for r in events],
            ["started", "measured; comparison pending", "failed"],
        )
        self.assertEqual(events[1]["measured"]["logits"], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(events[2]["measured"], events[1]["measured"])
        report = read(self.folder / "native-recheck.json")
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["records"]), 1)
        self.assertEqual(len(report["planned_keys"]), 2)
        self.assertEqual((report["attempted_calls"], report["observed_calls"]), (1, 1))
        before = {p.name: sha(p) for p in self.folder.glob("native-recheck*")}
        with self.patches(), self.assertRaises(FileExistsError):
            recheck.perform(self.root, PHASE, model_factory=AuthoredModel)
        self.assertEqual(
            before, {p.name: sha(p) for p in self.folder.glob("native-recheck*")}
        )

    def test_recheck_forward_failure_keeps_unobserved_attempt_and_nonfinite_detail(
        self,
    ):
        self.bank()

        class FailedForward(AuthoredModel):
            def measure(self, case, key):
                self.calls += 1
                self.last_attempt = {
                    "input_sha256": self.requests[key]["input_sha256"],
                    "selected": [float("inf")],
                }
                raise FloatingPointError("authored independent forward failure")

        with self.patches(), self.assertRaises(FloatingPointError):
            recheck.perform(self.root, PHASE, model_factory=FailedForward)
        events = audit.json_lines(self.folder / "native-recheck.jsonl")
        self.assertEqual([r["status"] for r in events], ["started", "failed"])
        self.assertEqual(
            events[-1]["last_native_attempt"]["selected"], [{"nonfinite": "inf"}]
        )
        report = read(self.folder / "native-recheck.json")
        self.assertFalse(report["passed"])
        self.assertEqual((report["attempted_calls"], report["observed_calls"]), (1, 0))
        self.assertEqual(report["failure"]["type"], "FloatingPointError")
        self.assertEqual(len(report["records"]), 1)
        self.assertEqual(len(report["planned_keys"]), 2)


if __name__ == "__main__":
    unittest.main()
