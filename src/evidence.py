"""Strict records and byte identities shared by the execution boundary."""

import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pairs(values):
    result = {}
    for key, value in values:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def loads(text):
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)


def read(path):
    return loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(
            value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2
        )
        stream.write("\n")


def diagnostic(value):
    if type(value) is float and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    if isinstance(value, dict):
        return {key: diagnostic(item) for key, item in value.items()}
    if isinstance(value, list):
        return [diagnostic(item) for item in value]
    return value
