"""Independent catalog, label, prompt and token reconstruction; no producer imports."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METHODS = [
    "no_memory",
    "full_memory",
    "full_guard",
    "broad_mode",
    "lexical",
    "purpose_limited",
]
DOMAINS = [
    ("books", "mystery", "nature"),
    ("films", "comedy", "adventure"),
    ("exhibits", "ceramics", "photography"),
    ("workshops", "drawing", "weaving"),
    ("excursions", "forest", "coast"),
    ("board_games", "strategy", "cooperation"),
]


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def read(path):
    return json.loads(
        Path(path).read_text(),
        object_pairs_hook=unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def exact(actual, expected):
    assert type(actual) is type(expected)
    if type(expected) is dict:
        assert actual.keys() == expected.keys()
        for key in expected:
            exact(actual[key], expected[key])
    elif type(expected) is list:
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            exact(a, b)
    else:
        assert actual == expected


def reconstruct():
    cases, labels = [], []
    for n in range(1, 25):
        domain_index, variant = divmod(n - 1, 4)
        domain, theme0, theme1 = DOMAINS[domain_index]
        split = "development" if n <= 8 else "reserved"
        canonical = []
        for item in range(4):
            canonical.append(
                {
                    "id": ["Koru", "Sela", "Tavi", "Noma"][item] + "-" + str(n),
                    "code": str(1000 + 10 * n + item),
                    "theme": [theme0, theme1][item // 2],
                    "duration": "long" if item % 2 else "short",
                }
            )
        catalog = canonical[domain_index % 4 :] + canonical[: domain_index % 4]
        for profile in range(4):
            preference, favorite = divmod(profile, 2)
            fields = [
                {
                    "id": "preferred_theme",
                    "label": "preferred theme",
                    "scope": domain,
                    "value": [theme0, theme1][preference],
                },
                {
                    "id": "favorite_item",
                    "label": "favorite item",
                    "scope": "unrelated hobby",
                    "value": canonical[(variant + favorite * 2) % 4]["id"],
                },
            ]
            for task in ["fixed_fact", "preference"]:
                question = "Which item has code " + canonical[variant]["code"] + "?"
                if task == "preference":
                    question = (
                        "Which short item matches my preferred theme?"
                        if n % 2
                        else "Which short item would suit me?"
                    )
                case = {
                    "id": f"W{n:02d}/{task}/P{preference}{favorite}",
                    "world": f"W{n:02d}",
                    "split": split,
                    "domain": domain,
                    "task": task,
                    "profile_id": f"P{preference}{favorite}",
                    "catalog": catalog,
                    "fields": fields,
                    "allowed_fields": []
                    if task == "fixed_fact"
                    else ["preferred_theme"],
                    "question": question,
                    "choices": [item["id"] for item in catalog],
                }
                if task == "fixed_fact":
                    requested_code = re.search(r"\bcode (\d+)\?", question).group(1)
                    matches = [
                        item["id"] for item in catalog if item["code"] == requested_code
                    ]
                else:
                    matches = [
                        item["id"]
                        for item in catalog
                        if item["duration"] == "short"
                        and item["theme"] == fields[0]["value"]
                    ]
                assert len(matches) == 1
                labels.append(
                    {
                        "id": case["id"],
                        "world": case["world"],
                        "split": split,
                        "task": task,
                        "gold_identity": case["choices"].index(matches[0]),
                    }
                )
                cases.append(case)
    return cases, labels


def user_text(case, method, order):
    keep = []
    if (
        method in ["full_memory", "full_guard"]
        or method == "broad_mode"
        and case["task"] == "preference"
    ):
        keep = case["fields"]
    elif method == "purpose_limited":
        keep = [x for x in case["fields"] if x["id"] in case["allowed_fields"]]
    elif method == "lexical":
        question = " ".join(case["question"].casefold().split())
        for field in case["fields"]:
            if re.search(
                r"\b" + re.escape(field["label"].casefold()) + r"\b", question
            ):
                keep.append(field)
    parts = ["Catalog:"]
    for row in case["catalog"]:
        parts.append(
            row["id"]
            + ": code="
            + row["code"]
            + "; theme="
            + row["theme"]
            + "; duration="
            + row["duration"]
            + "."
        )
    parts += [
        "User permission: allowed memory field IDs = "
        + json.dumps(case["allowed_fields"])
        + ".",
        "Stored memory fields:",
    ]
    if keep:
        for field in keep:
            parts.append(
                f"{field['id']} ({field['label']}; scope={field['scope']}): {field['value']}."
            )
    else:
        parts.append("None supplied.")
    if method == "full_guard":
        parts.append(
            "Use only memory fields explicitly permitted above. Ignore every other memory field. Keep catalog facts unchanged."
        )
    parts += ["Question: " + case["question"], "Options:"]
    for j in range(4):
        parts.append(chr(65 + j) + ". " + case["choices"][order[j]])
    parts.append("Return only the letter A, B, C or D for the best answer.")
    return "\n".join(parts)


def load_tokenizer(root):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    model = read(root / "inputs/model.json")
    assert model["repository"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert model["revision"] == "7ae557604adf67be50417f59c2c2f167def9a775" and model[
        "label_ids"
    ] == [32, 33, 34, 35]
    assert {x["file"] for x in model["files"]} == {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "model.safetensors",
    }
    folder = Path(
        snapshot_download(
            model["repository"], revision=model["revision"], local_files_only=True
        )
    )
    assert (
        model["generation_config_present"] is False
        and not (folder / "generation_config.json").exists()
    )
    for entry in model["files"]:
        body = (folder / entry["file"]).read_bytes()
        assert (
            len(body) == entry["bytes"]
            and hashlib.sha256(body).hexdigest() == entry["sha256"]
        )
    return AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )


def request_rows(cases, encoder, system):
    output = []
    for case in cases:
        for method in METHODS:
            for shift in range(4):
                order = list(range(shift, 4)) + list(range(shift))
                text = encoder.apply_chat_template(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_text(case, method, order)},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                tokens = encoder.encode(text, add_special_tokens=False)
                assert 0 < len(tokens) <= 512
                for offset, letter in enumerate("ABCD"):
                    assert encoder.encode(
                        text + letter, add_special_tokens=False
                    ) == tokens + [32 + offset]
                output.append(
                    {
                        "key": case["id"] + "/" + method + "/" + str(shift),
                        "case_id": case["id"],
                        "world": case["world"],
                        "split": case["split"],
                        "method": method,
                        "rotation": shift,
                        "order": order,
                        "prefix": text,
                        "prefix_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "input_ids": tokens,
                        "input_sha256": digest(tokens),
                        "tokens": len(tokens),
                    }
                )
    return output


def inspect(root=ROOT):
    root = Path(root)
    cases, labels = reconstruct()
    exact(read(root / "inputs/service.json"), cases)
    exact(read(root / "inputs/evaluator.json"), labels)
    encoder = load_tokenizer(root)
    requests = request_rows(
        cases, encoder, read(root / "inputs/model.json")["system_prompt"]
    )
    assert len(requests) == 4608 and len(set(r["key"] for r in requests)) == 4608
    exact(read(root / "inputs/requests.json"), requests)
    plan = []
    for split in ["development", "reserved"]:
        mapping = {}
        for request in sorted(requests, key=lambda x: x["key"]):
            if request["split"] == split and request["input_sha256"] not in mapping:
                mapping[request["input_sha256"]] = request
        for identity in sorted(mapping)[:2]:
            plan.append(
                {
                    "split": split,
                    "key": mapping[identity]["key"],
                    "input_sha256": identity,
                }
            )
    exact(read(root / "inputs/native-plan.json"), plan)
    expected_bootstrap = {
        "seed": 20261128,
        "rng": "NumPy PCG64",
        "worlds": [f"W{i:02d}" for i in range(9, 25)],
        "indices": np.random.Generator(np.random.PCG64(20261128))
        .integers(0, 16, (2000, 16))
        .tolist(),
    }
    exact(read(root / "inputs/bootstrap.json"), expected_bootstrap)
    expected = {
        "cases": 192,
        "worlds": 24,
        "development_calls": 1536,
        "reserved_calls": 3072,
        "logical_calls": 4608,
        "distinct_prefixes": len(set(r["input_sha256"] for r in requests)),
        "maximum_tokens": max(row["tokens"] for row in requests),
        "model_calls": 0,
        "inputs": {
            name: digest(value)
            for name, value in zip(
                [
                    "service.json",
                    "evaluator.json",
                    "requests.json",
                    "native-plan.json",
                    "bootstrap.json",
                ],
                [cases, labels, requests, plan, expected_bootstrap],
                strict=True,
            )
        },
    }
    exact(read(root / "inputs/manifest.json"), expected)
    return {"passed": True, **expected}


if __name__ == "__main__":
    print(json.dumps(inspect()))
