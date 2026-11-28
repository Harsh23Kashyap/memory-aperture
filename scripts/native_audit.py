"""Separately written native scorer for fixed authored and corpus rechecks."""

import gc
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import time

from scripts.check_intervention_inputs import digest, read, request_rows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


for variable, value in {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "PYTORCH_ENABLE_MPS_FALLBACK": "0",
    "PYTORCH_MPS_FAST_MATH": "0",
}.items():
    os.environ[variable] = value


class IndependentModel:
    def __init__(self, root):
        root = Path(root)
        frozen = read(root / "inputs/runtime.json")
        lock = dict(
            line.split("==", 1)
            for line in (root / "requirements.lock").read_text().splitlines()
            if line and not line.startswith("#")
        )
        assert len(lock) == 39 and frozen["packages"] == lock
        assert (
            frozen["python"] == platform.python_version()
            and frozen["implementation"] == platform.python_implementation()
        )
        assert (
            frozen["system"] == platform.system()
            and frozen["release"] == platform.release()
            and frozen["machine"] == platform.machine()
        )
        assert all(
            importlib.metadata.version(name) == version
            for name, version in lock.items()
        )
        self.runtime_sha = sha(root / "inputs/runtime.json")
        self.model_sha = sha(root / "inputs/model.json")
        self.system_prompt = read(root / "inputs/model.json")["system_prompt"]
        config = read(root / "inputs/model.json")
        assert (
            config["repository"] == "Qwen/Qwen2.5-0.5B-Instruct"
            and config["revision"] == "7ae557604adf67be50417f59c2c2f167def9a775"
        )
        assert config["label_ids"] == [32, 33, 34, 35]
        required = {
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "merges.txt",
            "vocab.json",
            "model.safetensors",
        }
        assert type(config["generation_config_present"]) is bool
        if config["generation_config_present"]:
            required.add("generation_config.json")
        assert (
            len(config["files"]) == len(required)
            and {r["file"] for r in config["files"]} == required
        )
        from huggingface_hub import snapshot_download
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        assert torch.backends.mps.is_available()
        folder = Path(
            snapshot_download(
                config["repository"], revision=config["revision"], local_files_only=True
            )
        )
        assert (folder / "generation_config.json").exists() is config[
            "generation_config_present"
        ]
        for row in config["files"]:
            file = folder / row["file"]
            assert file.stat().st_size == row["bytes"] and sha(file) == row["sha256"]
        self.torch = torch
        torch.manual_seed(20261128)
        torch.set_num_threads(2)
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, trust_remote_code=False, local_files_only=True
        )
        self.network = (
            AutoModelForCausalLM.from_pretrained(
                folder,
                trust_remote_code=False,
                local_files_only=True,
                weights_only=True,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .to("mps")
            .eval()
        )
        assert (
            not self.network.training
            and self.network.config._attn_implementation == "eager"
        )
        assert all(
            p.device.type == "mps" and p.dtype == torch.float32
            for p in self.network.parameters()
            if p.is_floating_point()
        )
        self.calls = 0
        self.observed = 0
        self.last_attempt = None
        self.hook = self.network.register_forward_pre_hook(
            self.observe, with_kwargs=True
        )

    def observe(self, module, args, kwargs):
        self.observed += 1
        values = kwargs["input_ids"].cpu().tolist()
        mask = kwargs["attention_mask"].cpu().tolist()
        self.last_attempt.update(
            actual_input_ids=values[0] if len(values) == 1 else values,
            actual_shape=list(kwargs["input_ids"].shape),
            actual_mask=mask,
            actual_use_cache=kwargs.get("use_cache"),
            observed_calls=self.observed,
        )
        assert (
            len(values) == 1
            and mask == [[1] * len(values[0])]
            and kwargs.get("use_cache") is False
        )

    def measure(self, case, request_key):
        self.last_attempt = {
            "status": "preparing",
            "request_key": request_key,
            "attempted_calls": self.calls,
            "observed_calls": self.observed,
        }
        request = next(
            r
            for r in request_rows([case], self.tokenizer, self.system_prompt)
            if r["key"] == request_key
        )
        torch = self.torch
        tensor = torch.tensor([request["input_ids"]], dtype=torch.int64, device="mps")
        start = time.perf_counter()
        self.calls += 1
        self.last_attempt.update(status="forward_started", attempted_calls=self.calls)
        with torch.inference_mode():
            result = self.network(
                input_ids=tensor,
                attention_mask=torch.ones_like(tensor),
                use_cache=False,
                return_dict=True,
            ).logits
            assert tuple(result.shape[:2]) == (1, request["tokens"])
            vector = result[0, -1, :].cpu().double()
            values = [float(vector[i]) for i in [32, 33, 34, 35]]
            self.last_attempt.update(
                status="measured", logits=values, vocabulary_size=len(vector)
            )
            finite = torch.isfinite(vector)
            if not bool(finite.all()):
                self.last_attempt["nonfinite_vocabulary_entries"] = int((~finite).sum())
                raise ValueError("Independent full-vocabulary measurement is nonfinite")
            total = float(torch.logsumexp(vector, dim=0))
            maximum = int(torch.argmax(vector))
            high = float(vector[maximum])
            torch.mps.synchronize()
        assert self.calls == self.observed
        assert self.last_attempt["actual_input_ids"] == request["input_ids"]
        mass = math.fsum(math.exp(value - total) for value in values)
        assert math.isfinite(mass) and 0 <= mass <= 1 + 1e-12
        return request, {
            "logits": values,
            "tokens": request["tokens"],
            "native_call": self.calls,
            "observed_calls": self.observed,
            "actual_shape": [1, request["tokens"]],
            "actual_input_ids": self.last_attempt["actual_input_ids"],
            "observed_input_sha256": digest(self.last_attempt["actual_input_ids"]),
            "mask": "singleton all-one",
            "use_cache": False,
            "runtime_sha256": self.runtime_sha,
            "model_sha256": self.model_sha,
            "elapsed_ms": (time.perf_counter() - start) * 1000,
            "vocabulary_size": len(vector),
            "full_logsumexp": total,
            "full_vocabulary_argmax": maximum,
            "full_vocabulary_maximum": high,
            "option_probability_mass": mass,
            "full_maximum_is_option": maximum in [32, 33, 34, 35],
        }

    def close(self):
        self.hook.remove()
        del self.network
        gc.collect()
        self.torch.mps.empty_cache()


def compare(original, repeat):
    for name in (
        "actual_input_ids",
        "observed_input_sha256",
        "actual_shape",
        "tokens",
        "runtime_sha256",
        "model_sha256",
        "mask",
        "use_cache",
    ):
        assert original[name] == repeat[name], name
    left, right = original["logits"], repeat["logits"]
    assert len(left) == len(right) == 4
    assert all(type(x) in (int, float) and math.isfinite(x) for x in left + right)
    assert all(abs(a - b) <= 1e-4 for a, b in zip(left, right, strict=True))

    def probability(values):
        high = max(values)
        terms = [math.exp(v - high) for v in values]
        return [v / math.fsum(terms) for v in terms]

    a, b = probability(left), probability(right)
    assert all(
        abs(x - y) <= 1e-6 and round(x, 6) == round(y, 6)
        for x, y in zip(a, b, strict=True)
    )
    assert min(range(4), key=lambda i: (-a[i], i)) == min(
        range(4), key=lambda i: (-b[i], i)
    )
