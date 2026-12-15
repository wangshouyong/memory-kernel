# SPDX-License-Identifier: Apache-2.0
"""internal-task：checkpoint 根 + 离线复核（tamper-evident，A2 的廉价替代）。

契约：`docs/ANCHOR-VERIFY.md`。本文件锁住六件事：
① 同账本 root 逐位可复现；② append 后 root 必变；③ 篡改 content / hash → FAIL；
④ 删除/截断 → FAIL；⑤ prev_root 链；⑥ 空账本边界。另加 CLI（独立实现）与本模块的
逐位一致性，证明"外部方不 import 本系统也能复核"。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from memory_kernel.anchor_root import (  # noqa: E402
    CHECKPOINT_VERSION,
    Checkpoint,
    CheckpointVerification,
    checkpoint_root,
    make_checkpoint,
    verify_checkpoint,
)
from memory_kernel.canon import DOMAIN_CHECKPOINT, digest  # noqa: E402
from memory_kernel.ledger import AnchorLedger, record_hash  # noqa: E402

KEY = b"0123456789abcdef0123456789abcdef"
VERIFY_SCRIPT = os.path.join(ROOT, "scripts", "verify_ledger.py")

#: 空账本根的固定常量（锁算法：任何人可离线复算，不依赖本系统）。
EMPTY_ROOT = "5f699db6899255ac00e3b632f1530cf5b3eb789c13a175f95db3bf316ad8765f"


def _ledger(texts=("alpha", "beta", "gamma"), key: bytes = KEY) -> AnchorLedger:
    led = AnchorLedger(None, key)
    for index, text in enumerate(texts):
        led.append(text, source_id="s1", episode_id="e1", turn_index=index)
    return led


class RootTest(unittest.TestCase):
    def test_root_is_bitwise_reproducible(self):
        led = _ledger()
        manual = digest(DOMAIN_CHECKPOINT, *[rec.record_hash for rec in led.records])
        self.assertEqual(checkpoint_root(led), manual)
        # 等价的三种输入形态（ledger / tuple / 裸哈希序列）必须同根
        self.assertEqual(checkpoint_root(tuple(led.records)), manual)
        self.assertEqual(checkpoint_root([rec.record_hash for rec in led.records]), manual)
        # 重建一份同内容账本 → 同根（无时钟、无随机、无 I/O 影响）
        self.assertEqual(checkpoint_root(_ledger()), manual)

    def test_root_is_independent_of_store_key_boundary(self):
        # 边界的可执行证据：root 只覆盖 record_hash，而 record_hash 不含签名。
        # 换一把 HMAC 密钥 → 签名不同，但 root 相同。所以 root 证明"链未被改写"，
        # 不证明"谁写的"（D-PB-1：归属/双签名属 A2）。
        left = _ledger()
        right = _ledger(key=b"fedcba9876543210fedcba9876543210")
        self.assertEqual(checkpoint_root(left), checkpoint_root(right))
        self.assertNotEqual(left.records[0].signature, right.records[0].signature)

    def test_empty_root_is_fixed_constant(self):
        self.assertEqual(checkpoint_root([]), digest(DOMAIN_CHECKPOINT))
        self.assertEqual(checkpoint_root(()), EMPTY_ROOT)

    def test_append_changes_root(self):
        led = _ledger()
        before = checkpoint_root(led)
        led.append("delta", source_id="s1", episode_id="e1", turn_index=3)
        self.assertNotEqual(checkpoint_root(led), before)

    def test_root_alone_cannot_see_content_edit(self):
        # 这是 verify_checkpoint 必须重算 content_hash / record_hash 的原因：
        # 根只拼 record_hash，改 content 而不动 record_hash 时根不变。
        led = _ledger()
        tampered = list(led.records)
        tampered[1] = replace(tampered[1], content="beta-TAMPERED")
        self.assertEqual(checkpoint_root(tampered), checkpoint_root(led.records))


class CheckpointTest(unittest.TestCase):
    def test_make_checkpoint_fields(self):
        led = _ledger()
        cp = make_checkpoint(led)
        self.assertIsInstance(cp, Checkpoint)
        self.assertEqual(cp.version, CHECKPOINT_VERSION)
        self.assertEqual((cp.seq_start, cp.seq_end, cp.count), (0, 3, 3))
        self.assertEqual(cp.last_seq, 2)
        self.assertEqual(cp.last_hash, led.records[-1].record_hash)
        self.assertIsNone(cp.prev_root)
        self.assertEqual(cp.root, checkpoint_root(led))
        self.assertIsInstance(verify_checkpoint(led, cp), CheckpointVerification)

    def test_checkpoint_stays_valid_after_append(self):
        led = _ledger(("alpha", "beta"))
        first = make_checkpoint(led)
        led.append("gamma", source_id="s1", episode_id="e1", turn_index=2)
        verdict = verify_checkpoint(led, first)
        self.assertTrue(verdict.ok, verdict.describe())
        later = make_checkpoint(led)
        self.assertEqual(later.count, 3)
        self.assertNotEqual(later.root, first.root)
        # 旧的 seq_end 冻结在 2：区间仍是 [0,2)，不随 append 漂移
        self.assertEqual(first.seq_end, 2)

    def test_seq_range_window(self):
        led = _ledger()
        cp = make_checkpoint(led, seq_range=(1, 3))
        self.assertEqual((cp.seq_start, cp.seq_end, cp.count), (1, 3, 2))
        self.assertEqual(cp.last_seq, 2)
        self.assertEqual(cp.root, digest(DOMAIN_CHECKPOINT, *[r.record_hash for r in led.records[1:3]]))
        self.assertTrue(verify_checkpoint(led, cp).ok)
        # 只导出被覆盖的前缀也应当 PASS
        self.assertTrue(verify_checkpoint(list(led.records)[:3], cp).ok)

    def test_seq_range_validation(self):
        led = _ledger()
        with self.assertRaises(ValueError):
            make_checkpoint(led, seq_range=(0, 4))
        with self.assertRaises(ValueError):
            make_checkpoint(led, seq_range=(2, 1))
        with self.assertRaises(TypeError):
            make_checkpoint(led, seq_range=("0", "3"))
        with self.assertRaises(TypeError):
            make_checkpoint(["0" * 64])  # 裸哈希不能拿来建 checkpoint（缺 seq）

    def test_json_roundtrip_and_strict_schema(self):
        cp = make_checkpoint(_ledger(), prev_root="a" * 64)
        again = Checkpoint.from_json(cp.to_json())
        self.assertEqual(again, cp)
        self.assertEqual(again.to_dict(), cp.to_dict())
        with self.assertRaises(ValueError):
            Checkpoint.from_dict({**cp.to_dict(), "extra": 1})
        incomplete = cp.to_dict()
        del incomplete["seq_end"]
        with self.assertRaises(ValueError):
            Checkpoint.from_dict(incomplete)
        with self.assertRaises(ValueError):
            Checkpoint(**{**cp.to_dict(), "version": 2})
        with self.assertRaises(ValueError):
            Checkpoint(**{**cp.to_dict(), "count": 2})  # count 必须 == seq_end - seq_start
        with self.assertRaises(ValueError):
            Checkpoint(**{**cp.to_dict(), "last_seq": 0})

    def test_empty_ledger_checkpoint(self):
        led = _ledger(())
        cp = make_checkpoint(led)
        self.assertEqual((cp.count, cp.seq_start, cp.seq_end), (0, 0, 0))
        self.assertIsNone(cp.last_seq)
        self.assertIsNone(cp.last_hash)
        self.assertEqual(cp.root, EMPTY_ROOT)
        self.assertTrue(verify_checkpoint(led, cp).ok)
        self.assertTrue(verify_checkpoint([], cp).ok)
        # 空 checkpoint 对后续已 append 的账本仍合法；反过来则必须 FAIL（截断）
        led.append("alpha", source_id="s1", episode_id="e1")
        self.assertTrue(verify_checkpoint(led, cp).ok)
        non_empty = make_checkpoint(led)
        verdict = verify_checkpoint(AnchorLedger(None, KEY), non_empty)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "truncated")


class TamperTest(unittest.TestCase):
    def _checkpoint(self):
        led = _ledger()
        return led.records, make_checkpoint(led)

    def test_tampered_content_fails(self):
        records, cp = self._checkpoint()
        tampered = list(records)
        tampered[1] = replace(tampered[1], content="beta-TAMPERED")
        verdict = verify_checkpoint(tampered, cp)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "content_hash_mismatch")
        self.assertEqual(verdict.seq, 1)
        self.assertEqual(verdict.expected, hashlib.sha256(b"beta-TAMPERED").hexdigest())
        self.assertEqual(verdict.actual, records[1].content_hash)

    def test_tampered_content_hash_without_record_hash_fails(self):
        records, cp = self._checkpoint()
        tampered = list(records)
        digest_hex = hashlib.sha256(b"beta-TAMPERED").hexdigest()
        tampered[1] = replace(tampered[1], content="beta-TAMPERED", content_hash=digest_hex)
        verdict = verify_checkpoint(tampered, cp)
        self.assertFalse(verdict.ok)
        self.assertEqual((verdict.reason, verdict.seq), ("record_hash_mismatch", 1))

    def test_tampered_record_hash_fails(self):
        records, cp = self._checkpoint()
        tampered = list(records)
        tampered[1] = replace(tampered[1], record_hash="f" * 64)
        verdict = verify_checkpoint(tampered, cp)
        self.assertFalse(verdict.ok)
        self.assertEqual((verdict.reason, verdict.seq), ("record_hash_mismatch", 1))

    def test_tampered_prev_hash_fails(self):
        records, cp = self._checkpoint()
        tampered = list(records)
        tampered[2] = replace(tampered[2], prev_hash="a" * 64)
        verdict = verify_checkpoint(tampered, cp)
        self.assertFalse(verdict.ok)
        self.assertIn(verdict.reason, {"record_hash_mismatch", "prev_hash_mismatch"})
        self.assertEqual(verdict.seq, 2)

    def test_whole_chain_rewrite_is_detected_by_external_root(self):
        # tamper-evident 的全部意义：有写权限者可以把整条链重算得自洽，
        # 但算不出旧 checkpoint 的 root。
        original = _ledger()
        cp = make_checkpoint(original)
        forked = _ledger(("alpha", "beta", "gamma-but-rewritten"))
        self.assertTrue(verify_checkpoint(forked, cp).ok is False)
        verdict = verify_checkpoint(forked, cp)
        self.assertEqual(verdict.reason, "root_mismatch")
        self.assertEqual(verdict.expected, cp.root)
        self.assertNotEqual(verdict.actual, cp.root)
        # 再确认"重写后的链本身是自洽的"：以它自己为基准建 checkpoint 会 PASS
        self.assertTrue(verify_checkpoint(forked, make_checkpoint(forked)).ok)

    def test_deleted_middle_record_fails(self):
        records, cp = self._checkpoint()
        truncated = [records[0], records[2]]
        verdict = verify_checkpoint(truncated, cp)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "truncated")
        self.assertEqual(verdict.seq, 2)

    def test_truncated_export_fails(self):
        records, cp = self._checkpoint()
        verdict = verify_checkpoint(list(records)[:2], cp)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "truncated")

    def test_reordered_records_fail(self):
        records, cp = self._checkpoint()
        swapped = [records[1], records[0], records[2]]
        verdict = verify_checkpoint(swapped, cp)
        self.assertFalse(verdict.ok)
        self.assertIn(verdict.reason, {"seq_mismatch", "prev_hash_mismatch", "content_hash_mismatch"})


class ChainTest(unittest.TestCase):
    def test_prev_root_chain(self):
        led = _ledger(("alpha", "beta"))
        first = make_checkpoint(led)
        led.append("gamma", source_id="s1", episode_id="e1", turn_index=2)
        led.append("delta", source_id="s1", episode_id="e1", turn_index=3)
        second = make_checkpoint(led, prev_root=first.root)
        self.assertTrue(verify_checkpoint(led, second, prev=first).ok)
        # 旧 checkpoint 仍独立成立（前缀不可改写）
        self.assertTrue(verify_checkpoint(led, first).ok)

    def test_incremental_chain_style(self):
        # 第二种合法链式：新 checkpoint 只覆盖 [prev_end, now)
        led = _ledger(("alpha", "beta"))
        first = make_checkpoint(led)
        led.append("gamma", source_id="s1", episode_id="e1", turn_index=2)
        incremental = make_checkpoint(led, prev_root=first.root, seq_range=(2, 3))
        self.assertTrue(verify_checkpoint(led, incremental, prev=first).ok)

    def test_prev_root_mismatch_fails(self):
        led = _ledger()
        first = make_checkpoint(led, seq_range=(0, 2))
        second = make_checkpoint(led, seq_range=(2, 3), prev_root="a" * 64)
        verdict = verify_checkpoint(led, second, prev=first)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "prev_root_mismatch")
        self.assertEqual(verdict.expected, first.root)

    def test_prev_coverage_gap_fails(self):
        # 既没有包含前一个窗口、也没有紧接其后 → 链断（窗口 [1,3) 落在 [0,2) 中间）
        led = _ledger()
        first = make_checkpoint(led, seq_range=(0, 2))
        gapped = make_checkpoint(led, seq_range=(1, 3), prev_root=first.root)
        verdict = verify_checkpoint(led, gapped, prev=first)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "prev_coverage_gap")

    def test_prev_coverage_reversal_fails(self):
        # 新快照的覆盖终点早于前一个 = 倒退
        led = _ledger()
        first = make_checkpoint(led)
        rewound = make_checkpoint(led, seq_range=(0, 2), prev_root=first.root)
        verdict = verify_checkpoint(led, rewound, prev=first)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "prev_coverage_reversal")

    def test_prev_invalid_fails(self):
        # prev 自身对同一账本不成立（root 被换掉）→ 链式验证必须 FAIL
        led = _ledger()
        first = make_checkpoint(led, seq_range=(0, 2))
        second = make_checkpoint(led, seq_range=(2, 3), prev_root=first.root)
        broken_prev = replace(first, root="c" * 64)
        verdict = verify_checkpoint(led, replace(second, prev_root=broken_prev.root),
                                    prev=broken_prev)
        self.assertFalse(verdict.ok)
        self.assertTrue(verdict.reason.startswith("prev_invalid:"), verdict.reason)


class CliTest(unittest.TestCase):
    """CLI 是独立实现（不 import memory_kernel）：它与模块必须逐位一致。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="anchor-cli-")
        cls.ledger = AnchorLedger(os.path.join(cls.tmp, "ledger.jsonl"), KEY)
        for index, text in enumerate(("alpha", "beta", "gamma")):
            cls.ledger.append(text, source_id="s1", episode_id="e1", turn_index=index)
        cls.path = os.path.join(cls.tmp, "ledger.jsonl")
        cls.cp = make_checkpoint(cls.ledger)
        cls.cp_path = os.path.join(cls.tmp, "checkpoint.json")
        with open(cls.cp_path, "w", encoding="utf-8") as fh:
            fh.write(cls.cp.to_json())
        # 篡改副本：改第 1 条 content（保持文件其余字节一致）
        with open(cls.path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        rows[1]["content"] = "beta-TAMPERED"
        cls.bad_path = os.path.join(cls.tmp, "tampered.jsonl")
        with open(cls.bad_path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        # 删除中间记录的副本
        cls.del_path = os.path.join(cls.tmp, "deleted.jsonl")
        with open(cls.del_path, "w", encoding="utf-8") as fh:
            for row in (rows[0], rows[2]):
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        # 根被换掉的 checkpoint
        cls.bad_cp_path = os.path.join(cls.tmp, "checkpoint-bad.json")
        with open(cls.bad_cp_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({**cls.cp.to_dict(), "root": "b" * 64}, sort_keys=True))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run(self, *args):
        return subprocess.run(
            [sys.executable, VERIFY_SCRIPT, *args],
            capture_output=True, text=True, timeout=120,
        )

    def test_root_pass(self):
        result = self._run("--ledger", self.path, "--root", self.cp.root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS root:", result.stdout)
        self.assertIn(self.cp.root, result.stdout)
        self.assertIn("records=3", result.stdout)

    def test_checkpoint_pass_and_root_parity(self):
        result = self._run("--ledger", self.path, "--checkpoint", self.cp_path)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS checkpoint:", result.stdout)
        self.assertIn(self.cp.root, result.stdout)  # 独立实现复算出的根与模块一致

    def test_tampered_content_fail(self):
        result = self._run("--ledger", self.bad_path, "--root", self.cp.root)
        self.assertEqual(result.returncode, 1)
        self.assertTrue(result.stdout.startswith("FAIL"), result.stdout)
        self.assertIn("content_hash_mismatch", result.stdout)
        self.assertIn("seq=1", result.stdout)
        self.assertIn("expected=", result.stdout)
        self.assertIn("actual=", result.stdout)

    def test_deleted_record_fail(self):
        result = self._run("--ledger", self.del_path, "--checkpoint", self.cp_path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL", result.stdout)

    def test_root_mismatch_fail(self):
        result = self._run("--ledger", self.path, "--checkpoint", self.bad_cp_path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("root mismatch:", result.stdout)
        self.assertIn(self.cp.root, result.stdout)  # actual 被打印出来，便于定位

    def test_missing_ledger_fail(self):
        result = self._run("--ledger", os.path.join(self.tmp, "nope.jsonl"), "--root", self.cp.root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL input:", result.stdout)

    def test_json_array_and_records_wrapper_accepted(self):
        with open(self.path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        array_path = os.path.join(self.tmp, "export.json")
        with open(array_path, "w", encoding="utf-8") as fh:
            json.dump(rows, fh)
        wrapper_path = os.path.join(self.tmp, "export-wrapper.json")
        with open(wrapper_path, "w", encoding="utf-8") as fh:
            json.dump({"records": rows}, fh)
        for path in (array_path, wrapper_path):
            result = self._run("--ledger", path, "--root", self.cp.root)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(self.cp.root, result.stdout)

    def test_prev_checkpoint_chain_cli(self):
        first = make_checkpoint(self.ledger, seq_range=(0, 2))
        second = make_checkpoint(self.ledger, seq_range=(2, 3), prev_root=first.root)
        first_path = os.path.join(self.tmp, "cp-first.json")
        second_path = os.path.join(self.tmp, "cp-second.json")
        with open(first_path, "w", encoding="utf-8") as fh:
            fh.write(first.to_json())
        with open(second_path, "w", encoding="utf-8") as fh:
            fh.write(second.to_json())
        result = self._run("--ledger", self.path, "--checkpoint", second_path,
                           "--prev-checkpoint", first_path)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS checkpoint:", result.stdout)
        # 换一个不相关的前序 checkpoint → 必须 FAIL 并指出 prev_root
        wrong_path = os.path.join(self.tmp, "cp-first-wrong.json")
        with open(wrong_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({**first.to_dict(), "root": "d" * 64}, sort_keys=True))
        result = self._run("--ledger", self.path, "--checkpoint", second_path,
                           "--prev-checkpoint", wrong_path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL prev_root mismatch:", result.stdout)


if __name__ == "__main__":
    unittest.main()
