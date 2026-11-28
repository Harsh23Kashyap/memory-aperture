import pickle
from pathlib import Path
import tempfile
import unittest

from src.read_arrays import Record, decode_array, read_records


def array_record(shape, specification, body, *, fortran=False, endian="<"):
    dtype = Record(
        "dtype", (specification, False, True), (3, endian, None, None, None, -1, -1, 0)
    )
    return Record("array", (), (1, shape, dtype, fortran, body))


class InertArrayTests(unittest.TestCase):
    def test_primitive_data_roundtrip(self):
        value = {"data": [["hello", "world"], ["repeated", "repeated"]]}
        self.assertEqual(read_records(pickle.dumps(value, protocol=4)), value)

    def test_fortran_indices_and_integer_endianness(self):
        body = b"".join(n.to_bytes(8, "big", signed=True) for n in (1, -2, 3, 4, 5, 6))
        value = array_record((2, 3), "i8", body, fortran=True, endian=">")
        self.assertEqual(decode_array(value), [[1, 3, 5], [-2, 4, 6]])

    def test_unicode_dimensions_and_padding(self):
        body = "A\0猫\0🙂\0Z\0".encode("utf-32-le")
        self.assertEqual(
            decode_array(array_record((2, 2), "U2", body)), [["A", "猫"], ["🙂", "Z"]]
        )

    def test_object_arrays_only_contain_strings(self):
        value = array_record((1, 2), "O8", ["left", "right"], endian="|")
        self.assertEqual(decode_array(value), [["left", "right"]])
        value.state[4][0] = {"nested": "object"}
        with self.assertRaises(ValueError):
            decode_array(value)

    def test_object_pickle_lists_use_c_order_even_with_fortran_flag(self):
        value = array_record(
            (2, 3), "O8", ["1", "2", "3", "4", "5", "6"], fortran=True, endian="|"
        )
        self.assertEqual(decode_array(value), [["1", "2", "3"], ["4", "5", "6"]])

    def test_reduce_cannot_call_a_function(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "must-not-exist"

            class Payload:
                def __reduce__(self):
                    return eval, (f"open({str(target)!r}, 'w').write('executed')",)

            data = pickle.dumps(Payload(), protocol=4)
            with self.assertRaises(ValueError):
                read_records(data)
            self.assertFalse(target.exists())

    def test_trailing_payload_is_rejected(self):
        with self.assertRaises(ValueError):
            read_records(pickle.dumps({"ok": []}, protocol=4) + b"extra")

    def test_truncated_array_bytes_are_rejected(self):
        with self.assertRaises(ValueError):
            decode_array(array_record((2, 2), "i8", b"\0" * 24))

    def test_undeclared_dtype_is_rejected(self):
        with self.assertRaises(ValueError):
            decode_array(array_record((1, 1), "f8", b"\0" * 8))

    def test_large_file_is_rejected(self):
        with self.assertRaises(ValueError):
            read_records(b"x" * 10_000_001)

    def test_duplicate_keys_are_rejected(self):
        data = b"\x80\x04}(\x8c\x01aK\x01\x8c\x01aK\x02u."
        with self.assertRaises(ValueError):
            read_records(data)


if __name__ == "__main__":
    unittest.main()
