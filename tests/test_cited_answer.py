# SPDX-License-Identifier: Apache-2.0
"""最小回答契约（`text` + `cites`）：**只核验引用，不判措辞、不改写文本**。

用户裁决（2026-11-20）：模型爱怎么说就怎么说；只要引用是真的。所以这里没有
claim 分段、没有骨架/否定/归属规则——只有一条：`quote` 必须是被引记录原文的逐字子串。

状态名故意写成 `citations_*`：我们只声明"**引用**可核验"，不声明"回答正确"
（责任边界见 `docs/PRODUCT-SURFACE.md` §2.4）。
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from memory_kernel import AnchorLedger  # noqa: E402
from planz_api import ApiError  # noqa: E402
from planz_api import __main__ as api_cli  # noqa: E402

KEY = b"0123456789abcdef0123456789abcdef"
ZHENGZHOU = "记住：我住在郑州。只回复 OK。"
CHANGYUAN = "更正一下：不是郑州了，我搬到长垣了。只回复 OK。"


class CitedAnswerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        tmp = Path(self._tmp.name)
        path = tmp / "ledger.jsonl"
        led = AnchorLedger(path, KEY)
        led.append(ZHENGZHOU, source_id="s", episode_id="e1", turn_index=0, speaker="user",
                   occurred_at="2026-11-19T06:00:00Z")
        led.append(CHANGYUAN, source_id="s", episode_id="e2", turn_index=0, speaker="user",
                   occurred_at="2026-11-19T06:01:00Z")
        self.service = api_cli.build_service({
            "PLANZ_LEDGER_KEY": KEY.hex(),
            "PLANZ_API_LEDGER_PATH": str(path),
            "PLANZ_API_STATE_DIR": str(tmp / "state"),
        })

    def test_valid_citations_keep_text_verbatim(self) -> None:
        text = "你 11-19 说在郑州，11-19 又说搬到长垣，按最近一次你现在在长垣。"
        out = self.service.answer_cited(text, [
            {"anchor": "a_000000", "quote": ZHENGZHOU},
            {"anchor": "a_000001", "quote": CHANGYUAN},
        ])
        self.assertEqual(out["state"], "citations_verified")
        self.assertEqual(out["valid"], 2)
        self.assertEqual(out["text"], text)          # 一个字都不改
        self.assertEqual(out["citations"][0]["occurred_at"], "2026-11-19T06:00:00Z")

    def test_substring_quote_is_accepted(self) -> None:
        out = self.service.answer_cited("我在郑州。", [
            {"anchor": "a_000000", "quote": "我住在郑州"}])
        self.assertEqual(out["state"], "citations_verified")

    def test_bad_quote_makes_answer_unverifiable(self) -> None:
        bad = self.service.answer_cited("我在郑州。", [
            {"anchor": "a_000000", "quote": "我住在北京"}])
        self.assertEqual(bad["state"], "citations_unverifiable")
        self.assertEqual(bad["citations"][0]["reason"], "quote_not_verbatim")

    def test_partial_citations(self) -> None:
        out = self.service.answer_cited("混合。", [
            {"anchor": "a_000000", "quote": ZHENGZHOU},
            {"anchor": "a_000001", "quote": "这句话不在原文里"},
        ])
        self.assertEqual(out["state"], "citations_partial")
        self.assertEqual((out["valid"], out["invalid"]), (1, 1))

    def test_unknown_anchor(self) -> None:
        out = self.service.answer_cited("随便。", [
            {"anchor": "a_999999", "quote": "x"}])
        self.assertEqual(out["state"], "citations_unverifiable")
        self.assertEqual(out["citations"][0]["reason"], "anchor_unavailable")

    def test_no_citations_is_uncited(self) -> None:
        out = self.service.answer_cited("我猜你在长垣。", [])
        self.assertEqual(out["state"], "uncited")
        self.assertEqual(out["text"], "我猜你在长垣。")

    def test_forgotten_record(self) -> None:
        self.service.forget("a_000000", emitted_at="2026-11-20T00:00:00Z")
        out = self.service.answer_cited("我在郑州。", [
            {"anchor": "a_000000", "quote": ZHENGZHOU}])
        self.assertEqual(out["state"], "citations_unverifiable")
        self.assertEqual(out["citations"][0]["reason"], "forgotten")

    def test_malformed_requests_are_400(self) -> None:
        with self.assertRaises(ApiError) as ctx:
            self.service.answer_cited("", [])
        self.assertEqual(ctx.exception.status, 400)
        with self.assertRaises(ApiError):
            self.service.answer_cited("x", "not-a-list")
        with self.assertRaises(ApiError):
            self.service.answer_cited("x", [{"anchor": "", "quote": "q"}])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
