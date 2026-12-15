# SPDX-License-Identifier: Apache-2.0
"""Preserve the bytes used for repair replay, slot payloads and slot storage."""

import tempfile
import unittest
from pathlib import Path

from memory_kernel import canon, repair, slot_contract
from planz_slotstore import slot_store


class CanonicalJSONTests(unittest.TestCase):
    encoders = (canon.canonical_json, repair._canonical_json,
                slot_contract._canonical_json, slot_store._canonical_json)

    def test_legacy_bytes(self):
        # Pre-cleanup encoding. Do not normalize nested strings or escape CJK.
        obj = {"z": "汉\n", "a": [True, None, {"z": 1.0, "a": "e\u0301"}]}
        expected = '{"a":[true,null,{"a":"e\u0301","z":1.0}],"z":"汉\\n"}'.encode("utf-8")
        for encode in self.encoders:
            with self.subTest(module=encode.__module__):
                self.assertEqual(encode(obj=obj).encode("utf-8"), expected)
                self.assertEqual(encode(dict(reversed(obj.items()))).encode("utf-8"), expected)

    def test_slot_files_preserve_framing(self):
        with tempfile.NamedTemporaryFile(delete=False) as file:
            path = Path(file.name)
        self.addCleanup(path.unlink, missing_ok=True)
        self.addCleanup(path.with_name(path.name + ".tmp").unlink, missing_ok=True)
        obj = {"z": "汉\n", "a": True}
        expected = '{"a":true,"z":"汉\\n"}'.encode("utf-8")
        slot_store._atomic_write_json(path, obj)
        self.assertEqual(path.read_bytes(), expected)
        path.write_bytes(b"")
        slot_store._append_jsonl(path, obj)
        slot_store._append_jsonl(path, obj)
        self.assertEqual(path.read_bytes(), (expected + b"\n") * 2)

    def test_invalid_payloads_are_not_coerced(self):
        cyclic = {}
        cyclic["self"] = cyclic
        for encode in self.encoders:
            with self.subTest(module=encode.__module__):
                with self.assertRaises(TypeError):
                    encode({"content": b"bytes"})
                with self.assertRaises(ValueError):
                    encode(cyclic)
