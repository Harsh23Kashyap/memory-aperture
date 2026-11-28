"""Exact chat prefixes and four cyclic answer orders for each owned policy input."""

import hashlib
from pathlib import Path

from src.catalogs import METHODS, digest, user_prompt
from src.evidence import read, sha


def tokenizer(root):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    config = read(Path(root) / "inputs/model.json")
    if config["label_ids"] != [32, 33, 34, 35]:
        raise ValueError("The four declared continuation identities changed")
    folder = Path(
        snapshot_download(
            config["repository"], revision=config["revision"], local_files_only=True
        )
    )
    for row in config["files"]:
        path = folder / row["file"]
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError("Pinned tokenizer/model bytes changed")
    if (folder / "generation_config.json").exists() != config[
        "generation_config_present"
    ]:
        raise ValueError("Optional artifact presence changed")
    return AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )


def prepare(cases, encoder, system_prompt):
    result = []
    for case in cases:
        for method in METHODS:
            for rotation in range(4):
                order = [(i + rotation) % 4 for i in range(4)]
                user = user_prompt(case, method, order)
                prefix = encoder.apply_chat_template(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids = encoder.encode(prefix, add_special_tokens=False)
                if not ids or len(ids) > 512:
                    raise ValueError(
                        "Prepared prefix is empty or exceeds the fixed token bound"
                    )
                for letter, label in zip("ABCD", [32, 33, 34, 35], strict=True):
                    if encoder.encode(
                        prefix + letter, add_special_tokens=False
                    ) != ids + [label]:
                        raise ValueError(
                            "Answer continuation does not preserve the causal prefix"
                        )
                result.append(
                    {
                        "key": f"{case['id']}/{method}/{rotation}",
                        "case_id": case["id"],
                        "world": case["world"],
                        "split": case["split"],
                        "method": method,
                        "rotation": rotation,
                        "order": order,
                        "prefix": prefix,
                        "prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
                        "input_ids": ids,
                        "input_sha256": digest(ids),
                        "tokens": len(ids),
                    }
                )
    return result
