# SPDX-License-Identifier: Apache-2.0
"""verbatim 的 char_span 上界回归（SPEC-DECISIONS-v0.1 §2.1「坐标约定」/ §2.2）。

规范原文：
  * §2.1：`char_span` 是「在来源中的码点区间 `[l, r)`」；「`char_span` 与引用 `offset`
    均以 NFC 后的**码点**计，**左闭右开**」。
  * §2.2：「`content_fragment` 必须是 `l0_anchor.content` 的连续子串，**且 span 落在
    `char_span` 内**」。

因此引用占用 `[offset, offset+len(quote))`，落在窗口内的充要条件是
`char_span[0] <= offset` **且** `offset+len(quote) <= char_span[1]`。
右端**相等合法**（最后一个被引码点是 end-1）；`end == char_span[1] + 1` 才越界。

历史缺陷：Tier 0 只校验了下界 `char_span[0] <= offset`，上界**全仓无人校验**，
于是 char_span=(0,10) 的记录可以引 [5,20) 而通过 verbatim。本文件守住这个边界。
"""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memory_kernel import AnchorLedger, Claim, Citation, enforce  # noqa: E402
from memory_kernel.obligations import apply_obligations  # noqa: E402

KEY = hashlib.sha256(b"test-key").digest()

# 无反义词/否定/时间项/量词的句子：让 preserve_negation / preserve_temporal 在
# "引用是内容前缀"时全部通过，从而本文件只测 char_span 边界这一件事。
SENT = "The team shipped the release on schedule and the users are glad."


class CharSpanUpperBoundTest(unittest.TestCase):
    def setUp(self):
        self.ledger = AnchorLedger(None, KEY)

    def _append(self, char_span, turn=0):
        return self.ledger.append(
            SENT,
            source_id="s0",
            episode_id="s1",
            turn_index=turn,
            char_span=char_span,
        )

    # ---- 负例：越过 char_span[1] 必须硬拒（不是降级） ------------------------ #
    def test_quote_crossing_char_span_end_is_rejected(self):
        # char_span=(0,10) 但引用占 [5,20)：内容是逐字子串，位置却越出窗口
        rec = self._append((0, 10))
        quote = rec.content[5:20]
        self.assertEqual(rec.content[5:20], quote)  # 前置：内容确实是连续子串
        res = enforce(self.ledger, Claim(Citation(rec.id, 5, quote)))
        self.assertEqual(res.verdict, "rejected")
        self.assertEqual(res.rejected_cause, "verbatim")
        failed = {p.name for p in res.failed if not p.passed}
        self.assertEqual(failed, {"verbatim"})
        # 硬拒，不是软降级：verdict 不允许出现 degraded
        self.assertIn("verbatim", res.hard_failed)
        self.assertEqual(res.degrade_reasons, ())
        detail = [p.detail for p in res.failed if p.name == "verbatim"][0]
        self.assertIn("char_span", detail)

    def test_one_past_char_span_end_is_rejected(self):
        # 边界外侧一格：end == char_span[1] + 1 → 必须拒
        rec = self._append((0, 20))
        quote = rec.content[10:21]
        res = enforce(self.ledger, Claim(Citation(rec.id, 10, quote)))
        self.assertEqual(res.verdict, "rejected")
        self.assertEqual(res.rejected_cause, "verbatim")

    def test_predicate_level_upper_bound(self):
        # 直接调谓词层：越界 → verbatim False，且不产出后续谓词（早退）
        rec = self._append((0, 10))
        results = apply_obligations(rec, rec.content[5:20], 5, scope_mode="record")
        self.assertEqual([r.name for r in results], ["verbatim"])
        self.assertFalse(results[0].passed)
        self.assertEqual(results[0].severity, "hard")

    # ---- 正例：合法边界 end == char_span[1] 必须通过 ------------------------ #
    def test_quote_ending_exactly_at_char_span_end_passes(self):
        rec = self._append((0, 20))
        quote = rec.content[10:20]  # end == 20 == char_span[1]
        self.assertEqual(10 + len(quote), rec.char_span[1])  # 前置：右端恰好相等
        res = enforce(self.ledger, Claim(Citation(rec.id, 10, quote)))
        self.assertEqual(res.verdict, "verified", res.failed)
        # EnforcementResult.failed 携带全部谓词结果（含通过项），这里要求无一失败
        self.assertTrue(all(p.passed for p in res.failed), res.failed)

    def test_quote_filling_whole_char_span_passes(self):
        # 引用恰好铺满窗口 [8, 30)
        rec = self._append((8, 30))
        start = 8
        quote = rec.content[start:30]
        results = apply_obligations(rec, quote, start, scope_mode="record")
        by_name = {r.name: r for r in results}
        self.assertTrue(by_name["verbatim"].passed)

    # ---- 默认路径：char_span 恒为 (0, len(content)) → 判定逐字节不变 --------- #
    def test_default_span_is_full_content_and_unchanged(self):
        rec = self._append(None)
        self.assertEqual(rec.char_span, (0, len(rec.content)))
        res = enforce(self.ledger, Claim(Citation(rec.id, 0, rec.content)))
        self.assertEqual(res.verdict, "verified")

    # ---- 既有失败画像的文案与判定不变（避免"顺手改坏"） --------------------- #
    def test_lower_bound_violation_keeps_legacy_message(self):
        # 下界 char_span[0]=8 > offset=0：这是**修复前就有**的拒绝路径
        rec = self._append((8, len(SENT)))
        quote = rec.content[0:10]
        res = enforce(self.ledger, Claim(Citation(rec.id, 0, quote)))
        self.assertEqual(res.verdict, "rejected")
        self.assertEqual(res.rejected_cause, "verbatim")
        detail = [p.detail for p in res.failed if p.name == "verbatim"][0]
        self.assertEqual(detail, f"quote is not the contiguous substring at [0,{len(quote)})")

    def test_beyond_content_keeps_legacy_message(self):
        rec = self._append(None)
        offset = len(rec.content) - 3
        quote = rec.content[offset:] + "XY"  # end > len(content)
        results = apply_obligations(rec, quote, offset, scope_mode="record")
        self.assertEqual([r.name for r in results], ["verbatim"])
        self.assertFalse(results[0].passed)
        end = offset + len(quote)
        self.assertEqual(
            results[0].detail,
            f"quote is not the contiguous substring at [{offset},{end})",
        )

    def test_negative_offset_still_rejected(self):
        rec = self._append(None)
        results = apply_obligations(rec, rec.content[0:5], -1, scope_mode="record")
        self.assertEqual([r.name for r in results], ["verbatim"])
        self.assertFalse(results[0].passed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
