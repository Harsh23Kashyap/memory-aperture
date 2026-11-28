"""Pinned singleton causal forwards with actual input and full-vocabulary diagnostics."""

import gc
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
os.environ["PYTORCH_MPS_FAST_MATH"] = "0"

from src.catalogs import digest
from src.evidence import read, sha


class Model:
    def __init__(self, root):
        root = Path(root)
        expected = read(root / "inputs/runtime.json")
        lock = dict(
            line.split("==", 1)
            for line in (root / "requirements.lock").read_text().splitlines()
            if line and not line.startswith("#")
        )
        if len(lock) != 39 or expected["packages"] != lock:
            raise ValueError("Runtime does not bind every exact locked package")
        current = {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "packages": {
                name: importlib.metadata.version(name) for name in expected["packages"]
            },
        }
        if current != expected or len(current["packages"]) != 39:
            raise ValueError("Frozen model runtime changed")
        self.runtime_sha256 = sha(root / "inputs/runtime.json")
        self.model_sha256 = sha(root / "inputs/model.json")
        config = read(root / "inputs/model.json")
        names = [row["file"] for row in config["files"]]
        required = {
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "merges.txt",
            "vocab.json",
            "model.safetensors",
        }
        if type(config["generation_config_present"]) is not bool:
            raise ValueError("Optional artifact presence must be explicit")
        if config["generation_config_present"]:
            required.add("generation_config.json")
        if set(names) != required or len(names) != len(required):
            raise ValueError("Incomplete or repeated model artifact table")
        if (
            config["repository"] != "Qwen/Qwen2.5-0.5B-Instruct"
            or config["revision"] != "7ae557604adf67be50417f59c2c2f167def9a775"
        ):
            raise ValueError("Unexpected model checkpoint")
        from huggingface_hub import snapshot_download
        import torch
        from transformers import AutoModelForCausalLM

        if not torch.backends.mps.is_available():
            raise RuntimeError("Pinned MPS device unavailable; no fallback")
        folder = Path(
            snapshot_download(
                config["repository"], revision=config["revision"], local_files_only=True
            )
        )
        if (folder / "generation_config.json").exists() != config[
            "generation_config_present"
        ]:
            raise ValueError("Optional model artifact presence changed")
        for item in config["files"]:
            path = folder / item["file"]
            if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
                raise ValueError("Pinned model/tokenizer artifact bytes changed")
        torch.manual_seed(20261128)
        torch.set_num_threads(2)
        self.torch = torch
        self.calls = self.observed = 0
        self.last_attempt = None
        self.config = config
        self.network = (
            AutoModelForCausalLM.from_pretrained(
                folder,
                local_files_only=True,
                trust_remote_code=False,
                weights_only=True,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .to("mps")
            .eval()
        )
        if any(
            p.device.type != "mps" or p.dtype != torch.float32
            for p in self.network.parameters()
            if p.is_floating_point()
        ):
            raise ValueError("Actual model parameters use another device/precision")
        if self.network.training or self.network.config._attn_implementation != "eager":
            raise ValueError("Actual model mode or attention changed")
        self.hook = self.network.register_forward_pre_hook(
            self.observe, with_kwargs=True
        )

    def observe(self, module, args, kwargs):
        self.observed += 1
        ids = kwargs["input_ids"].detach().cpu().tolist()
        mask = kwargs["attention_mask"].detach().cpu().tolist()
        self.last_attempt.update(
            observed_calls=self.observed,
            actual_shape=list(kwargs["input_ids"].shape),
            actual_input_ids=ids[0] if len(ids) == 1 else ids,
            actual_mask=mask,
            actual_use_cache=kwargs.get("use_cache"),
        )
        if (
            len(ids) != 1
            or mask != [[1] * len(ids[0])]
            or kwargs.get("use_cache") is not False
        ):
            raise ValueError("Actual singleton mask/cache contract changed")

    def score(self, request):
        self.last_attempt = {
            "status": "preparing",
            "request_key": request["key"],
            "attempted_calls": self.calls,
            "observed_calls": self.observed,
        }
        ids = request["input_ids"]
        if (
            not ids
            or len(ids) > 512
            or any(type(value) is not int or value < 0 for value in ids)
        ):
            raise ValueError("Invalid native token input")
        if digest(ids) != request["input_sha256"] or len(ids) != request["tokens"]:
            raise ValueError("Prepared native token identity changed")
        if (
            hashlib.sha256(request["prefix"].encode()).hexdigest()
            != request["prefix_sha256"]
        ):
            raise ValueError("Prepared prefix identity changed")
        torch = self.torch
        started = time.perf_counter()
        tensor = torch.tensor([ids], dtype=torch.long, device="mps")
        self.calls += 1
        self.last_attempt.update(status="forward_started", attempted_calls=self.calls)
        with torch.inference_mode():
            output = self.network(
                input_ids=tensor,
                attention_mask=torch.ones_like(tensor),
                use_cache=False,
                return_dict=True,
            ).logits
            if list(output.shape[:2]) != [1, len(ids)]:
                raise ValueError("Unexpected causal output shape")
            last = output[0, -1].detach().cpu().double()
            logits = last[self.config["label_ids"]].tolist()
            self.last_attempt.update(
                status="measured", logits=logits, vocabulary_size=len(last)
            )
            finite = torch.isfinite(last)
            if not bool(finite.all()):
                self.last_attempt["nonfinite_vocabulary_entries"] = int((~finite).sum())
                raise ValueError("Nonfinite full-vocabulary measurement")
            normalizer = float(torch.logsumexp(last, dim=0))
            maximum = int(torch.argmax(last))
            maximum_logit = float(last[maximum])
            torch.mps.synchronize()
        observed_ids = self.last_attempt["actual_input_ids"]
        if observed_ids != ids or self.calls != self.observed:
            raise ValueError("Actual forward input/count differs from its request")
        mass = math.fsum(math.exp(value - normalizer) for value in logits)
        if not math.isfinite(mass) or not 0 <= mass <= 1 + 1e-12:
            raise ValueError("Invalid full-vocabulary option mass")
        return {
            "logits": logits,
            "tokens": len(ids),
            "native_call": self.calls,
            "observed_calls": self.observed,
            "actual_shape": [1, len(ids)],
            "actual_input_ids": observed_ids,
            "observed_input_sha256": digest(observed_ids),
            "mask": "singleton all-one",
            "use_cache": False,
            "runtime_sha256": self.runtime_sha256,
            "model_sha256": self.model_sha256,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "vocabulary_size": len(last),
            "full_logsumexp": normalizer,
            "full_vocabulary_argmax": maximum,
            "full_vocabulary_maximum": maximum_logit,
            "option_probability_mass": mass,
            "full_maximum_is_option": maximum in self.config["label_ids"],
        }

    def close(self):
        self.hook.remove()
        del self.network
        gc.collect()
        self.torch.mps.empty_cache()
