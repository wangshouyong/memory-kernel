# SPDX-License-Identifier: Apache-2.0
"""记录发生时间 `occurred_at`（internal-task，2026-11-20）。

三件事：
1. **旧账本零变化**：没有 `occurred_at` 的记录，payload/哈希/序列化与之前逐字节一致
   （这里用固定哈希值做回归钉）。
2. **带上时间就进签名**：改时间戳 → 验签失败（ChainBroken），不是"元数据随便改"。
3. **跨会话更正**：`scenario_superseded` 在**不同会话**之间用 `occurred_at` 定顺序
   （同一会话仍按 `turn_index`）；缺时间 → 不判。
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from memory_kernel import AnchorLedger, ChainBroken  # noqa: E402
from memory_kernel.ledger import record_to_json  # noqa: E402
from planz_api import __main__ as api_cli  # noqa: E402

KEY = b"0123456789abcdef0123456789abcdef"
#: 无 occurred_at 的固定记录（改造前就已存在的形态）哈希——变了就说明旧账本指纹被破坏
LEGACY_RECORD_HASH = "3ed5ae3c025e07c5ff527f826346df6e585a5304b9c8469f69a12df77dfc22c2"


class OccurredAtCoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "ledger.jsonl"

    def test_legacy_record_hash_unchanged(self) -> None:
        led = AnchorLedger(self.path, KEY)
        rec = led.append("固定记录", source_id="s", episode_id="e", turn_index=0, speaker="user")
        self.assertEqual(rec.record_hash, LEGACY_RECORD_HASH)
        self.assertNotIn("occurred_at", record_to_json(rec))

    def test_occurred_at_roundtrip_and_is_signed(self) -> None:
        led = AnchorLedger(self.path, KEY)
        rec = led.append("带时间", source_id="s", episode_id="e", turn_index=0, speaker="user",
                         occurred_at="2026-11-19T00:00:00Z")
        self.assertEqual(record_to_json(rec)["occurred_at"], "2026-11-19T00:00:00Z")
        reloaded = AnchorLedger(self.path, KEY)          # 归载即整链验签
        self.assertEqual(reloaded.get(rec.id).occurred_at, "2026-11-19T00:00:00Z")

        # 篡改时间戳 → 验签失败（时间戳在签名覆盖范围内）
        text = self.path.read_text(encoding="utf-8")
        self.path.write_bytes(text.replace("2026-11-19T00:00:00Z",
                                           "2026-11-21T00:00:00Z").encode("utf-8"))
        with self.assertRaises(ChainBroken):
            AnchorLedger(self.path, KEY)


class CrossSessionSupersedeTest(unittest.TestCase):
    def _service(self, *, with_time: bool):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "ledger.jsonl"
        led = AnchorLedger(path, KEY)
        t1 = "2026-11-19T00:00:00Z" if with_time else None
        t2 = "2026-11-20T00:00:00Z" if with_time else None
        led.append("我住在郑州", source_id="s", episode_id="ep1", turn_index=0,
                   speaker="user", occurred_at=t1)
        led.append("不是郑州了，我搬到长垣了", source_id="s", episode_id="ep2", turn_index=0,
                   speaker="user", occurred_at=t2)
        return api_cli.build_service({
            "PLANZ_LEDGER_KEY": KEY.hex(),
            "PLANZ_API_LEDGER_PATH": str(path),
            "PLANZ_API_STATE_DIR": str(Path(tmp.name) / "state"),
        })

    def _answer_old(self, service) -> dict:
        return service.answer([{
            "type": "claim",
            "text": "我住在郑州",
            "cites": [{"anchor": "a_000000", "quote": "我住在郑州"}],
        }], context={"context_session_id": "ep1"})

    def test_cross_session_supersede_with_occurred_at(self) -> None:
        out = self._answer_old(self._service(with_time=True))
        self.assertEqual(out["summary"]["degraded"], 1)
        self.assertEqual(out["audit"][0]["degrade_reason"], "scenario_superseded")
        self.assertIn("后来被更正", out["text"])

    def test_without_time_no_cross_session_judgement(self) -> None:
        out = self._answer_old(self._service(with_time=False))
        self.assertEqual(out["summary"]["verified"], 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
