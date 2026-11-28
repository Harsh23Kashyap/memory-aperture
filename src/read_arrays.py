"""Read the release's NumPy pickle records as inert data, without unpickling."""

from dataclasses import dataclass
import math
import pickletools
import re
import struct


@dataclass
class Record:
    kind: str
    arguments: tuple
    state: object = None


ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


def read_records(payload):
    if len(payload) > 10_000_000:
        raise ValueError("Selected array file exceeds the declared size bound")
    stack, memo = [], {}
    marker = object()

    def marked():
        index = next(i for i in range(len(stack) - 1, -1, -1) if stack[i] is marker)
        values = stack[index + 1 :]
        del stack[index:]
        return values

    for number, (op, argument, position) in enumerate(pickletools.genops(payload)):
        if number > 1_000_000:
            raise ValueError("Opcode bound exceeded")
        name = op.name
        if name in {"PROTO", "FRAME"}:
            continue
        if name == "MARK":
            stack.append(marker)
        elif name in {
            "BININT",
            "BININT1",
            "BININT2",
            "LONG1",
            "LONG4",
            "BINUNICODE",
            "SHORT_BINUNICODE",
            "BINBYTES",
            "SHORT_BINBYTES",
        }:
            stack.append(argument)
        elif name == "NONE":
            stack.append(None)
        elif name in {"NEWTRUE", "NEWFALSE"}:
            stack.append(name == "NEWTRUE")
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif name in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[argument])
        elif name == "TUPLE":
            stack.append(tuple(marked()))
        elif name in {"TUPLE1", "TUPLE2", "TUPLE3"}:
            count = int(name[-1])
            values = tuple(stack[-count:])
            del stack[-count:]
            stack.append(values)
        elif name == "APPENDS":
            values = marked()
            if type(stack[-1]) is not list:
                raise ValueError("APPENDS target is not a list")
            stack[-1].extend(values)
        elif name == "SETITEMS":
            values = marked()
            if type(stack[-1]) is not dict or len(values) % 2:
                raise ValueError("Invalid dictionary record")
            for key, value in zip(values[::2], values[1::2], strict=True):
                if type(key) is not str or key in stack[-1]:
                    raise ValueError("Non-string or duplicate dataset key")
                stack[-1][key] = value
        elif name == "SETITEM":
            value, key = stack.pop(), stack.pop()
            if type(stack[-1]) is not dict or type(key) is not str or key in stack[-1]:
                raise ValueError("Invalid or duplicate dictionary key")
            stack[-1][key] = value
        elif name == "STACK_GLOBAL":
            symbol, module = stack.pop(), stack.pop()
            if (module, symbol) not in ALLOWED_GLOBALS:
                raise ValueError("Unsupported object descriptor")
            stack.append(("global", module, symbol))
        elif name == "REDUCE":
            arguments, descriptor = stack.pop(), stack.pop()
            if (
                type(descriptor) is not tuple
                or len(descriptor) != 3
                or descriptor[0] != "global"
                or type(arguments) is not tuple
            ):
                raise ValueError("Invalid inert reduction")
            if descriptor[2] == "_reconstruct":
                if arguments != (("global", "numpy", "ndarray"), (0,), b"b"):
                    raise ValueError("Unexpected array constructor metadata")
                stack.append(Record("array", arguments))
            elif descriptor[2] == "dtype":
                if len(arguments) != 3 or arguments[1:] != (False, True):
                    raise ValueError("Unexpected dtype metadata")
                stack.append(Record("dtype", arguments))
            else:
                raise ValueError("Descriptor is not an allowed data record")
        elif name == "BUILD":
            state = stack.pop()
            if type(stack[-1]) is not Record or stack[-1].state is not None:
                raise ValueError("Unexpected record state")
            stack[-1].state = state
        elif name == "STOP":
            if len(stack) != 1 or position + 1 != len(payload):
                raise ValueError("Trailing data or incomplete stack")
            return stack[0]
        else:
            raise ValueError("Unsupported pickle opcode: " + name)
    raise ValueError("Missing STOP")


def decode_array(record):
    if type(record) is not Record or record.kind != "array":
        raise ValueError("Expected an inert array record")
    state = record.state
    if type(state) is not tuple or len(state) != 5 or state[0] != 1:
        raise ValueError("Unsupported array state")
    _, shape, dtype, fortran, body = state
    if (
        type(shape) is not tuple
        or len(shape) != 2
        or any(type(n) is not int or not 0 < n <= 10000 for n in shape)
        or type(fortran) is not bool
    ):
        raise ValueError("Unsupported array dimensions/order")
    if type(dtype) is not Record or dtype.kind != "dtype":
        raise ValueError("Missing inert dtype")
    specification = dtype.arguments[0]
    ds = dtype.state
    if (
        type(ds) is not tuple
        or len(ds) != 8
        or ds[0] != 3
        or ds[1] not in ("<", ">", "|")
    ):
        raise ValueError("Unsupported dtype state")
    count = math.prod(shape)
    if specification == "O8":
        if (
            type(body) is not list
            or len(body) != count
            or any(type(x) is not str for x in body)
        ):
            raise ValueError("Only flat string object arrays are permitted")
        values = list(body)
        fortran = False
    else:
        match = re.fullmatch(r"(U|i)([0-9]+)", specification)
        if not match or type(body) is not bytes or ds[1] == "|":
            raise ValueError("Only fixed Unicode/int arrays are permitted")
        kind, size = match[1], int(match[2])
        width = 4 * size if kind == "U" else size
        if not 0 < width <= 10000 or len(body) != count * width:
            raise ValueError("Array byte count differs from declared dimensions")
        if kind == "U":
            encoding = "utf-32-le" if ds[1] == "<" else "utf-32-be"
            values = [
                body[i : i + width].decode(encoding).rstrip("\0")
                for i in range(0, len(body), width)
            ]
        else:
            if size != 8:
                raise ValueError("Only int64 is declared")
            values = list(struct.unpack(ds[1] + str(count) + "q", body))
    rows, columns = shape
    return [
        [
            values[j * rows + i] if fortran else values[i * columns + j]
            for j in range(columns)
        ]
        for i in range(rows)
    ]
