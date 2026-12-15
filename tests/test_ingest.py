# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""Tests for planz_ingest: three adapters, idempotency, error isolation, schema rejection,
injected append_fn, determinism, append-only index.

All fixtures are synthetic (no real chat, no network): HTTP is exercised with a fake fetcher.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planz_ingest import (ErrorCode, ImportIndex, IngestRecord, Message, SourceSpec,
                          canonical_json, fingerprint, ingest, parse_json_document,
                          parse_jsonl, validate_record)  # noqa: E402
from planz_ingest.schema import SchemaError  # noqa: E402
from planz_ingest.adapters import fetch_source  # noqa: E402


def rec(session_id="s1", source="src", title="t", messages=None):
    return {"session_id": session_id, "source": source, "title": title,
            "messages": messages if messages is not None else
            [{"role": "user", "text": "你好"}, {"role": "assistant", "text": "你好，有什么可以帮你"}]}


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name: str, content: str, encoding: str = "utf-8") -> Path:
        p = self.tmp / name
        p.write_text(content, encoding=encoding)
        return p

    def write_bytes(self, name: str, content: bytes) -> Path:
        p = self.tmp / name
        p.write_bytes(content)
        return p

    def index(self, name="index.jsonl") -> str:
        return str(self.tmp / name)


class TestJsonlAdapter(TmpCase):
    def test_parses_two_records(self):
        p = self.write("a.jsonl", json.dumps(rec("s1")) + "\n\n" + json.dumps(rec("s2")) + "\n")
        r = ingest(SourceSpec.jsonl(str(p)), self.index())
        self.assertEqual((r.total, r.imported, r.duplicates, r.rejected), (2, 2, 0, 0))
        self.assertEqual([x.session_id for x in r.records], ["s1", "s2"])
        self.assertEqual(r.records[0].messages[0].role, "user")
        self.assertEqual(r.records[0].source, "src")
        self.assertEqual(r.index_lines_after, 2)

    def test_malformed_line_isolated_batch_continues(self):
        p = self.write("b.jsonl", json.dumps(rec("s1")) + "\n{not json}\n" + json.dumps(rec("s2")) + "\n")
        r = ingest(SourceSpec.jsonl(str(p)), self.index())
        self.assertEqual((r.total, r.imported, r.rejected), (3, 2, 1))
        self.assertEqual(len(r.errors), 1)
        self.assertIs(r.errors[0].code, ErrorCode.E_JSON)
        self.assertEqual(r.errors[0].line, 2)
        self.assertEqual([x.session_id for x in r.records], ["s1", "s2"])

    def test_empty_file_reports_empty(self):
        p = self.write("empty.jsonl", "\n\n")
        r = ingest(SourceSpec.jsonl(str(p)), self.index())
        self.assertEqual(r.total, 0)
        self.assertIs(r.errors[-1].code, ErrorCode.E_EMPTY)

    def test_non_utf8_is_encoding_error(self):
        p = self.write_bytes("bad.jsonl", b'{"session_id":"s1"}\n\xff\xfe\n')
        r = ingest(SourceSpec.jsonl(str(p)), self.index())
        self.assertEqual(r.imported, 0)
        self.assertIs(r.errors[0].code, ErrorCode.E_ENCODING)

    def test_unknown_top_level_keys_ignored(self):
        row = rec("s1")
        row["contaminated"] = False
        row["n_msgs"] = 2
        p = self.write("c.jsonl", json.dumps(row) + "\n")
        r = ingest(SourceSpec.jsonl(str(p)), self.index())
        self.assertEqual(r.imported, 1)


class TestSingleFileAdapter(TmpCase):
    def test_json_list(self):
        p = self.write("l.json", json.dumps([rec("s1"), rec("s2")]))
        r = ingest(SourceSpec.json_file(str(p)), self.index())
        self.assertEqual((r.total, r.imported), (2, 2))

    def test_json_wrapped_sessions(self):
        p = self.write("w.json", json.dumps({"sessions": [rec("s1")]}))
        r = ingest(SourceSpec.json_file(str(p)), self.index())
        self.assertEqual(r.imported, 1)
        self.assertEqual(r.records[0].session_id, "s1")

    def test_json_single_record(self):
        p = self.write("one.json", json.dumps(rec("solo")))
        r = ingest(SourceSpec.json_file(str(p)), self.index())
        self.assertEqual((r.imported, r.records[0].session_id), (1, "solo"))

    def test_json_malformed_document(self):
        p = self.write("bad.json", "{oops")
        r = ingest(SourceSpec.json_file(str(p)), self.index())
        self.assertEqual(r.imported, 0)
        self.assertIs(r.errors[0].code, ErrorCode.E_JSON)

    def test_text_file_single_user_message(self):
        p = self.write("note.txt", "今天下午三点开会\n带笔记本\n")
        r = ingest(SourceSpec.text_file(str(p)), self.index())
        self.assertEqual((r.total, r.imported), (1, 1))
        r0 = r.records[0]
        self.assertEqual(r0.title, "note")
        self.assertEqual(r0.source, "txt")
        self.assertEqual(len(r0.messages), 1)
        self.assertEqual(r0.messages[0].role, "user")
        self.assertIn("今天下午三点开会", r0.messages[0].text)
        self.assertTrue(r0.session_id.startswith("txt-"))

    def test_text_empty_file(self):
        p = self.write("blank.txt", "   \n")
        r = ingest(SourceSpec.text_file(str(p)), self.index())
        self.assertEqual(r.imported, 0)
        self.assertIs(r.errors[0].code, ErrorCode.E_EMPTY)

    def test_text_session_id_deterministic(self):
        p = self.write("note.txt", "固定内容")
        a = ingest(SourceSpec.text_file(str(p)), self.index("i1.jsonl"))
        b = ingest(SourceSpec.text_file(str(p)), self.index("i2.jsonl"))
        self.assertEqual(a.records[0].session_id, b.records[0].session_id)
        self.assertEqual(fingerprint(a.records[0]), fingerprint(b.records[0]))


class TestHttpAdapter(TmpCase):
    def test_http_jsonl_via_fake_fetcher(self):
        payload = (json.dumps(rec("h1")) + "\n" + json.dumps(rec("h2")) + "\n").encode()
        calls = []

        def fake(url: str):
            calls.append(url)
            return payload

        r = ingest(SourceSpec.http("https://example.test/export.jsonl"), self.index(), fetcher=fake)
        self.assertEqual(r.imported, 2)
        self.assertEqual(calls, ["https://example.test/export.jsonl"])

    def test_http_json_sniffed(self):
        def fake(url):
            return json.dumps({"records": [rec("h1")]}).encode()
        r = ingest(SourceSpec.http("https://example.test/api/data"), self.index(), fetcher=fake)
        self.assertEqual(r.imported, 1)

    def test_http_text_sniffed(self):
        def fake(url):
            return "一行纯文本".encode()
        r = ingest(SourceSpec.http("https://example.test/note"), self.index(), fetcher=fake)
        self.assertEqual(r.imported, 1)
        self.assertEqual(r.records[0].messages[0].text, "一行纯文本")

    def test_http_without_fetcher_is_isolated_error(self):
        r = ingest(SourceSpec.http("https://example.test/x.jsonl"), self.index())
        self.assertEqual(r.imported, 0)
        self.assertIs(r.errors[0].code, ErrorCode.E_FETCH)

    def test_http_fetcher_raises_is_isolated(self):
        def boom(url):
            raise RuntimeError("network down")
        r = ingest(SourceSpec.http("https://example.test/x.jsonl"), self.index(), fetcher=boom)
        self.assertEqual(r.imported, 0)
        self.assertIs(r.errors[0].code, ErrorCode.E_FETCH)
        self.assertIn("network down", r.errors[0].detail)


class TestSchema(TmpCase):
    def _bad(self, mutate):
        row = rec()
        mutate(row)
        return row

    def test_rejections_are_schema_errors(self):
        cases = [
            lambda r: r.pop("session_id"),
            lambda r: r.__setitem__("session_id", "  "),
            lambda r: r.__setitem__("session_id", 42),
            lambda r: r.__setitem__("messages", "not-a-list"),
            lambda r: r.__setitem__("messages", []),
            lambda r: r.__setitem__("messages", [{"role": "system", "text": "x"}]),
            lambda r: r.__setitem__("messages", [{"role": "user", "text": 3}]),
            lambda r: r.__setitem__("messages", [{"role": "user", "text": "x", "ts": {}}]),
            lambda r: r.__setitem__("messages", [{"role": "user", "text": "x", "extra": 1}]),
            lambda r: r.__setitem__("title", 7),
        ]
        rows = [self._bad(m) for m in cases]
        lines = [json.dumps(rows[0])] + [json.dumps(r) for r in rows[1:]]
        p = self.write("bad_schema.jsonl", "\n".join(lines) + "\n")
        r = ingest(SourceSpec.jsonl(str(p)), self.index())
        self.assertEqual(r.total, len(rows))
        self.assertGreaterEqual(r.rejected, len(rows) - 1)
        for err in r.errors:
            self.assertIs(err.code, ErrorCode.E_SCHEMA)

    def test_validate_accepts_ts_types(self):
        for ts in (None, "2026-01-01T00:00:00+08:00", 1793193703):
            r = validate_record(rec("s1", messages=[{"role": "user", "text": "x", "ts": ts}]))
            self.assertEqual(r.messages[0].ts, ts)
        for bad in ({}, [], True):
            with self.assertRaises(SchemaError):
                validate_record(rec("s1", messages=[{"role": "user", "text": "x", "ts": bad}]))

    def test_validate_returns_frozen_record(self):
        r = validate_record(rec("s1"))
        self.assertIsInstance(r, IngestRecord)
        self.assertIsInstance(r.messages[0], Message)
        with self.assertRaises(Exception):
            r.session_id = "other"  # frozen dataclass


class TestIdempotency(TmpCase):
    def test_replay_same_source_skips_all(self):
        p = self.write("x.jsonl", json.dumps(rec("s1")) + "\n" + json.dumps(rec("s2")) + "\n")
        idx = self.index()
        first = ingest(SourceSpec.jsonl(str(p)), idx)
        second = ingest(SourceSpec.jsonl(str(p)), idx)
        self.assertEqual((first.imported, second.imported, second.duplicates), (2, 0, 2))
        self.assertEqual(second.index_lines_before, 2)
        self.assertEqual(second.index_lines_after, 2)
        self.assertEqual(len(Path(idx).read_text(encoding="utf-8").splitlines()), 2)

    def test_duplicate_within_one_batch(self):
        p = self.write("d.jsonl", json.dumps(rec("s1")) + "\n" + json.dumps(rec("s1")) + "\n")
        r = ingest(SourceSpec.jsonl(str(p)), self.index())
        self.assertEqual((r.imported, r.duplicates), (1, 1))

    def test_cross_format_dedupe(self):
        idx = self.index()
        p_jsonl = self.write("a.jsonl", json.dumps(rec("s1")) + "\n")
        p_json = self.write("a.json", json.dumps([rec("s1")]))
        a = ingest(SourceSpec.jsonl(str(p_jsonl)), idx)
        b = ingest(SourceSpec.json_file(str(p_json)), idx)
        self.assertEqual((a.imported, b.imported, b.duplicates), (1, 0, 1))
        self.assertEqual(a.fingerprints[0], fingerprint(validate_record(rec("s1"))))

    def test_source_label_not_in_fingerprint(self):
        a = validate_record(rec("s1", source="alpha"))
        b = validate_record(rec("s1", source="beta"))
        self.assertEqual(fingerprint(a), fingerprint(b))
        self.assertEqual(canonical_json(a), canonical_json(b))

    def test_content_change_changes_fingerprint(self):
        a = validate_record(rec("s1"))
        b = validate_record(rec("s1", title="other"))
        c = validate_record(rec("s1", messages=[{"role": "user", "text": "不同"}]))
        self.assertNotEqual(fingerprint(a), fingerprint(b))
        self.assertNotEqual(fingerprint(a), fingerprint(c))

    def test_index_append_only_keeps_existing_prefix(self):
        idx = self.index()
        existing = json.dumps({"fingerprint": "f" * 64, "session_id": "old", "source": "x"})
        with open(idx, "w", encoding="utf-8") as fh:
            fh.write(existing + "\n")
        p = self.write("x.jsonl", json.dumps(rec("s1")) + "\n")
        r = ingest(SourceSpec.jsonl(str(p)), idx)
        self.assertEqual(r.index_lines_before, 1)
        lines = Path(idx).read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], existing)
        self.assertEqual(len(lines), 2)

    def test_corrupt_index_line_reported_and_skipped(self):
        idx = self.index()
        with open(idx, "w", encoding="utf-8") as fh:
            fh.write("{corrupt\n")
        p = self.write("x.jsonl", json.dumps(rec("s1")) + "\n")
        r = ingest(SourceSpec.jsonl(str(p)), idx)
        self.assertEqual(r.imported, 1)
        self.assertEqual(len(r.index_warnings), 1)
        self.assertIs(r.index_warnings[0].code, ErrorCode.E_INDEX)


class TestAppendFn(TmpCase):
    def test_injected_append_fn_receives_records_in_order(self):
        p = self.write("x.jsonl", json.dumps(rec("s1")) + "\n" + json.dumps(rec("s2")) + "\n")
        seen = []
        r = ingest(SourceSpec.jsonl(str(p)), self.index(), append_fn=seen.append)
        self.assertEqual([x.session_id for x in seen], ["s1", "s2"])
        self.assertEqual(r.append_mode, "injected")
        self.assertTrue(all(isinstance(x, IngestRecord) for x in seen))

    def test_append_fn_failure_isolated_and_replayable(self):
        rows = [rec("ok1"), rec("bad"), rec("ok2")]
        p = self.write("x.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")
        idx = self.index()

        def sink(record):
            if record.session_id == "bad":
                raise RuntimeError("ledger write failed")

        first = ingest(SourceSpec.jsonl(str(p)), idx, append_fn=sink)
        self.assertEqual((first.imported, first.duplicates, first.rejected), (2, 0, 1))
        self.assertIs(first.errors[0].code, ErrorCode.E_APPEND)
        self.assertEqual(first.index_lines_after, 2)

        seen = []
        second = ingest(SourceSpec.jsonl(str(p)), idx, append_fn=lambda r: seen.append(r.session_id))
        self.assertEqual((second.imported, second.duplicates), (1, 2))
        self.assertEqual(seen, ["bad"])


class TestErrorIsolationAndDeterminism(TmpCase):
    def test_mixed_bad_batch_continues(self):
        lines = [
            json.dumps(rec("good1")),
            "{broken json",
            json.dumps({"session_id": "", "messages": [{"role": "user", "text": "x"}]}),
            json.dumps(rec("good2")),
        ]
        p = self.write("mixed.jsonl", "\n".join(lines) + "\n")
        r = ingest(SourceSpec.jsonl(str(p)), self.index())
        self.assertEqual((r.total, r.imported, r.rejected), (4, 2, 2))
        codes = sorted(e.code.value for e in r.errors)
        self.assertEqual(codes, ["E_JSON", "E_SCHEMA"])
        self.assertEqual(len(Path(r.index_path).read_text(encoding="utf-8").splitlines()), 2)

    def test_determinism_same_input_same_output(self):
        p = self.write("x.jsonl", json.dumps(rec("s1")) + "\n" + json.dumps(rec("s2")) + "\n")
        a = ingest(SourceSpec.jsonl(str(p)), self.index("i1.jsonl"))
        b = ingest(SourceSpec.jsonl(str(p)), self.index("i2.jsonl"))
        self.assertEqual(a.records, b.records)
        self.assertEqual(a.fingerprints, b.fingerprints)
        self.assertEqual(a.to_dict()["records"], b.to_dict()["records"])
        self.assertEqual(Path(a.index_path).read_bytes(), Path(b.index_path).read_bytes())

    def test_report_has_no_wall_clock_fields(self):
        p = self.write("x.jsonl", json.dumps(rec("s1")) + "\n")
        a = ingest(SourceSpec.jsonl(str(p)), self.index("i1.jsonl"))
        b = ingest(SourceSpec.jsonl(str(p)), self.index("i2.jsonl"))
        d1, d2 = a.to_dict(), b.to_dict()
        d1.pop("index_path")
        d2.pop("index_path")
        self.assertEqual(d1, d2)

    def test_unknown_kind_is_source_error(self):
        p = self.write("x.bin", "whatever")
        r = ingest(SourceSpec(kind="auto", path=str(p)), self.index())
        self.assertEqual(r.imported, 0)
        self.assertIs(r.errors[0].code, ErrorCode.E_SOURCE)


class TestPackageBoundaries(unittest.TestCase):
    """The ingest package must not depend on the core ledger or network libraries."""

    def test_no_forbidden_imports(self):
        import ast
        pkg = ROOT / "planz_ingest"
        forbidden_prefixes = ("memory_kernel", "requests", "httpx", "openai", "urllib",
                              "urllib3", "aiohttp", "socket", "http.client")
        for path in sorted(pkg.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            modules = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    modules.append(node.module)
            for mod in modules:
                self.assertFalse(mod.split(".")[0] in forbidden_prefixes,
                                 f"{path.name} imports forbidden module {mod!r}")

    def test_import_index_does_not_leak_state(self):
        idx = ImportIndex(str(Path(tempfile.mkdtemp()) / "idx.jsonl"))
        self.assertEqual(idx.lines_before, 0)
        self.assertEqual(idx.lines_appended, 0)


if __name__ == "__main__":
    unittest.main()
