# SPDX-License-Identifier: Apache-2.0
"""`planz_retention` 离线测试（internal-task-internal-task）：TTL/forget 联动 + 边界声明 + 幂等 + 审计链。

全部离线、无模型、无网络；时间全部显式注入（不读时钟）。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from planz_retention import (  # noqa: E402
    L0_DELETION_STATUS,
    RetentionChainBroken,
    RetentionEngine,
    RetentionError,
    RetentionRule,
    RetentionRuleSet,
    ReceiptView,
    SlotStoreAdapter,
)
from planz_retention.adapter import SlotStorePort, normalize_receipt  # noqa: E402

T0 = "2026-11-14T00:00:00Z"
T1 = "2026-11-15T00:00:00Z"
T2 = "2026-12-20T00:00:00Z"


# --------------------------------------------------------------------------- #
# fake 槽存储（协议注入；记录调用但不落盘加密）
# --------------------------------------------------------------------------- #
class FakeSlotStore:
    def __init__(self, slots: dict[str, tuple[str, ...]] | None = None) -> None:
        self.slots = dict(slots or {})
        self.forget_calls: list[dict] = []
        self.sweep_calls: list[str] = []
        self.pending_sweep: tuple[str, ...] = ()

    def forget(self, l0_id: str, *, at: str, reason: str) -> ReceiptView:
        self.forget_calls.append({"l0_id": l0_id, "at": at, "reason": reason})
        ids = list(self.slots.get(l0_id, ()))
        receipt = {
            "l0_id": l0_id, "at": at, "slot_ids": ids, "invalidated": ids, "shredded": ids,
            "needle_count": len(ids), "needle_sha256": [hashlib.sha256(s.encode()).hexdigest() for s in ids],
            "files_scanned": ["slot_events.jsonl"], "plaintext_hits": 0,
            "chain_ok": True, "chain_head": "a" * 64, "verified": True,
        }
        self.slots.pop(l0_id, None)
        return ReceiptView(receipt)

    def sweep(self, now: str) -> tuple[str, ...]:
        self.sweep_calls.append(now)
        out = self.pending_sweep
        self.pending_sweep = ()
        return out

    def slot_ids_for_l0(self, l0_id: str) -> tuple[str, ...]:
        return tuple(self.slots.get(l0_id, ()))


class TempCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="planz-retention-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.state = self.root / "retention"

    def make_engine(self, *, slots=None, policy=None, tenant=None) -> tuple[RetentionEngine, FakeSlotStore]:
        fake = FakeSlotStore(slots)
        eng = RetentionEngine(self.state, policy=policy or RetentionRuleSet(), slotstore=fake,
                             tenant_id=tenant)
        return eng, fake

    @staticmethod
    def row(l0_id: str, *, attrs=("password",), emitted_at=T0, source="s", tenant=None) -> dict:
        row = {"l0_id": l0_id, "source": source, "attributes": list(attrs),
               "emitted_at": emitted_at}
        if tenant is not None:
            row["tenant"] = tenant
        return row


# --------------------------------------------------------------------------- #
# 1. 策略
# --------------------------------------------------------------------------- #
class PolicyTest(unittest.TestCase):
    def test_precedence_most_specific_wins(self) -> None:
        policy = RetentionRuleSet(
            rules=(
                RetentionRule("default-attr", 30.0, attribute="password"),
                RetentionRule("tenant-attr", 7.0, tenant="t1", attribute="password"),
                RetentionRule("source-only", 90.0, source="s1"),
            ),
            default_ttl_days=None,
        )
        self.assertEqual(policy.ttl_days({"tenant": "t1", "attribute": "password"}), 7.0)
        self.assertEqual(policy.ttl_days({"tenant": "t2", "attribute": "password"}), 30.0)
        self.assertEqual(policy.ttl_days({"tenant": "t9", "source": "s1", "attribute": "x"}), 90.0)
        self.assertIsNone(policy.ttl_days({"tenant": "t9", "attribute": "x"}))

    def test_tie_break_by_rule_id(self) -> None:
        policy = RetentionRuleSet(rules=(
            RetentionRule("b-rule", 5.0, attribute="password"),
            RetentionRule("a-rule", 1.0, attribute="password"),
        ))
        self.assertEqual(policy.ttl_days({"attribute": "password"}), 1.0)

    def test_zero_ttl_expires_immediately(self) -> None:
        policy = RetentionRuleSet(rules=(RetentionRule("now", 0.0, attribute="password"),))
        self.assertEqual(policy.expires_at({"attribute": "password"}, T0), T0)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionRuleSet.from_dict({"rules": [{"ttl_days": -1}]})
        with self.assertRaises(ValueError):
            RetentionRuleSet.from_dict({"rules": [{"ttl_days": 1, "bogus": True}]})
        with self.assertRaises(ValueError):
            RetentionRuleSet(rules=(RetentionRule("a", 1.0), RetentionRule("a", 2.0)))
        with self.assertRaises(ValueError):
            RetentionRuleSet.from_dict({"unknown": 1})


# --------------------------------------------------------------------------- #
# 2. 到期计划
# --------------------------------------------------------------------------- #
class PlanExpiryTest(TempCase):
    def test_not_due_then_due(self) -> None:
        policy = RetentionRuleSet(rules=(RetentionRule("p", 1.0, attribute="password"),))
        eng, _ = self.make_engine(policy=policy)
        plan = eng.plan_expiry([self.row("l0-a")], now=T0)
        self.assertEqual(plan["summary"].get("not_yet"), 1)
        plan2 = eng.plan_expiry([self.row("l0-a")], now=T2)
        self.assertEqual(plan2["summary"].get("due"), 1)
        cand = plan2["candidates"][0]
        self.assertEqual(cand["expires_at"], T1)
        self.assertEqual(cand["attribute"], "password")

    def test_no_ttl_is_skipped_not_expired(self) -> None:
        eng, fake = self.make_engine(policy=RetentionRuleSet())  # default None
        plan = eng.plan_expiry([self.row("l0-a")], now=T2)
        self.assertEqual(plan["candidates"], [])
        self.assertEqual(plan["skipped_no_ttl"], 1)
        out = eng.run_expiry([self.row("l0-a")], now=T2)
        self.assertEqual(out["expire_events"], 0)
        self.assertEqual(fake.forget_calls, [])

    def test_plan_requires_l0_and_attributes(self) -> None:
        eng, _ = self.make_engine(policy=RetentionRuleSet(rules=(RetentionRule("p", 1.0),)))
        with self.assertRaises(RetentionError):
            eng.plan_expiry([{"attributes": ["a"], "emitted_at": T0}], now=T2)
        with self.assertRaises(RetentionError):
            eng.plan_expiry([{"l0_id": "x", "attributes": [], "emitted_at": T0}], now=T2)


# --------------------------------------------------------------------------- #
# 3. 到期执行：expire 事件 + sweep + forget 级联 + 幂等
# --------------------------------------------------------------------------- #
class RunExpiryTest(TempCase):
    def setUp(self) -> None:
        super().setUp()
        self.policy = RetentionRuleSet(rules=(RetentionRule("p", 1.0, attribute="password"),))
        self.eng, self.fake = self.make_engine(
            slots={"l0-a": ("s1", "s2"), "l0-b": ("s3",)}, policy=self.policy)
        self.fake.pending_sweep = ("s3",)

    def test_run_expiry_writes_events_and_cascades(self) -> None:
        out = self.eng.run_expiry([self.row("l0-a"), self.row("l0-b", attrs=("password",))], now=T2)
        self.assertEqual(sorted(out["applied_l0s"]), ["l0-a", "l0-b"])
        self.assertEqual(sorted(out["swept_slots"]), ["s3"])
        self.assertEqual(len(self.fake.sweep_calls), 1)
        self.assertEqual(len(self.fake.forget_calls), 2)
        self.assertTrue(all(c["reason"] == "retention_expired" for c in self.fake.forget_calls))
        kinds = [e["kind"] for e in self.eng.events()]
        self.assertEqual(kinds.count("expire"), 2)
        self.assertEqual(kinds.count("expire_applied"), 2)
        self.assertEqual(kinds.count("sweep"), 1)
        self.assertFalse(out["l0_deleted"])
        self.assertEqual(out["l0_deletion_status"], L0_DELETION_STATUS)
        report = self.eng.report()
        self.assertEqual(report["expired_l0s"], 2)
        self.assertTrue(report["chain"]["ok"])

    def test_run_expiry_is_idempotent(self) -> None:
        self.eng.run_expiry([self.row("l0-a")], now=T2)
        n_events = len(self.eng.events())
        n_forget = len(self.fake.forget_calls)
        out2 = self.eng.run_expiry([self.row("l0-a")], now=T2)
        self.assertEqual(out2["expire_events"], 0)
        self.assertEqual(len(self.eng.events()), n_events)
        self.assertEqual(len(self.fake.forget_calls), n_forget)

    def test_execute_requires_slotstore(self) -> None:
        eng = RetentionEngine(self.state, policy=self.policy, slotstore=None)
        with self.assertRaises(RetentionError):
            eng.run_expiry([self.row("l0-a")], now=T2)
        with self.assertRaises(RetentionError):
            eng.forget("l0-a", at=T2)

    def test_events_contain_no_plaintext_keys(self) -> None:
        self.eng.run_expiry([self.row("l0-a")], now=T2)
        blob = json.dumps([e for e in self.eng.events()], ensure_ascii=False)
        for key in ('"content"', '"text"', '"quote"', '"raw"'):
            self.assertNotIn(key, blob)
        with self.assertRaises(RetentionError):
            self.eng._append(kind="expire", at=T2, detail={"content": "secret"})


# --------------------------------------------------------------------------- #
# 4. forget 联动 + 级联计划 + 幂等 + 审计凭证
# --------------------------------------------------------------------------- #
class ForgetTest(TempCase):
    def setUp(self) -> None:
        super().setUp()
        self.eng, self.fake = self.make_engine(slots={"l0-x": ("s1", "s2")})

    def test_plan_forget_declares_l0_boundary(self) -> None:
        plan = self.eng.plan_forget("l0-x", at=T2)
        self.assertEqual(plan["slot_ids"], ["s1", "s2"])
        self.assertEqual(plan["l0_action"], "mark_forgotten_only")
        self.assertFalse(plan["l0_deleted"])
        self.assertEqual(plan["l0_deletion_status"], L0_DELETION_STATUS)
        self.assertIn("U14", plan["note"])

    def test_forget_applies_marker_cascade_and_receipt(self) -> None:
        out = self.eng.forget("l0-x", at=T2, reason="user_request")
        self.assertFalse(out["already_forgotten"])
        self.assertTrue(out["receipt"]["verified"])
        self.assertEqual(len(self.fake.forget_calls), 1)
        self.assertEqual(self.fake.forget_calls[0]["reason"], "user_request")
        self.assertTrue(self.eng.is_forgotten("l0-x"))
        self.assertEqual(self.eng.access_check("l0-x")["action"], "deny")
        self.assertFalse(self.eng.access_check("l0-x")["l0_deleted"])
        kinds = [e["kind"] for e in self.eng.events()]
        self.assertEqual(kinds, ["forget_marker", "forget_applied"])

    def test_forget_is_idempotent(self) -> None:
        self.eng.forget("l0-x", at=T2)
        n_events = len(self.eng.events())
        out2 = self.eng.forget("l0-x", at=T2)
        self.assertTrue(out2["already_forgotten"])
        self.assertEqual(out2["new_events"], 0)
        self.assertEqual(len(self.eng.events()), n_events)  # 不重复写事件
        self.assertEqual(len(self.fake.forget_calls), 2)    # 仍确保密钥已丢（幂等重放）

    def test_expiry_after_forget_does_not_double_cascade(self) -> None:
        policy = RetentionRuleSet(rules=(RetentionRule("p", 1.0, attribute="password"),))
        eng, fake = self.make_engine(slots={"l0-x": ("s1",)}, policy=policy)
        eng.forget("l0-x", at=T2)
        out = eng.run_expiry([self.row("l0-x")], now=T2)
        self.assertEqual(out["expire_events"], 0)
        self.assertEqual(len(fake.forget_calls), 1)


# --------------------------------------------------------------------------- #
# 5. 租户 / 审计链 / 确定性
# --------------------------------------------------------------------------- #
class IsolationAndChainTest(TempCase):
    def test_tenant_specific_ttl_only_matches_tenant(self) -> None:
        policy = RetentionRuleSet(rules=(RetentionRule("t1", 1.0, tenant="t1"),))
        eng, _ = self.make_engine(policy=policy, tenant="t1")
        plan_t1 = eng.plan_expiry([self.row("l0-a", tenant="t1")], now=T2)
        self.assertEqual(plan_t1["summary"].get("due"), 1)
        plan_t2 = eng.plan_expiry([self.row("l0-b", tenant="t2")], now=T2)
        self.assertEqual(plan_t2["summary"], {})
        self.assertEqual(plan_t2["skipped_no_ttl"], 1)

    def test_chain_detects_tampering(self) -> None:
        policy = RetentionRuleSet(rules=(RetentionRule("p", 1.0),))
        eng, _ = self.make_engine(slots={"l0-a": ()}, policy=policy)
        eng.run_expiry([self.row("l0-a")], now=T2)
        path = Path(eng.state_dir) / "retention_events.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        tampered = json.loads(lines[0])
        tampered["detail"]["expiry_key"] = "0" * 64
        lines[0] = json.dumps(tampered, ensure_ascii=False, sort_keys=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaises(RetentionChainBroken):
            RetentionEngine(eng.state_dir, policy=policy)

    def test_deterministic_event_hashes(self) -> None:
        policy = RetentionRuleSet(rules=(RetentionRule("p", 1.0, attribute="password"),))
        eng1, _ = self.make_engine(slots={"l0-a": ("s1",)}, policy=policy)
        eng1.run_expiry([self.row("l0-a")], now=T2)
        hashes1 = [e["event_hash"] for e in eng1.events()]
        state2 = self.root / "retention2"
        fake = FakeSlotStore({"l0-a": ("s1",)})
        eng2 = RetentionEngine(state2, policy=policy, slotstore=fake)
        eng2.run_expiry([self.row("l0-a")], now=T2)
        self.assertEqual(hashes1, [e["event_hash"] for e in eng2.events()])
        self.assertEqual(eng1.verify_chain()["head"], eng2.verify_chain()["head"])


# --------------------------------------------------------------------------- #
# 6. 边界声明（internal-task-internal-task 要求：不得表述为已删除 L0）
# --------------------------------------------------------------------------- #
class BoundaryDeclarationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = (ROOT / "docs" / "RETENTION.md")
        if not self.doc.exists():
            self.skipTest("docs/RETENTION.md not written yet")

    def test_doc_exists_and_declares_l0_boundary(self) -> None:
        text = self.doc.read_text(encoding="utf-8")
        for needle in ("L0 物理删除未实现", "U14", "L0 删除权", "不得表述为已删除"):
            self.assertIn(needle, text)

    def test_engine_report_never_claims_l0_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = RetentionEngine(Path(td) / "ret", policy=RetentionRuleSet())
            report = eng.report()
            self.assertFalse(report["l0_deleted"])
            self.assertIn("U14", report["l0_deletion_status"])
            self.assertIn("未实现", report["boundary"])


# --------------------------------------------------------------------------- #
# 7. 与真实 slotstore 的集成（crypto-shred + 槽状态 + 凭证 + L0 未删）
# --------------------------------------------------------------------------- #
def _deterministic_rng(seed: int = 0):
    state = {"n": seed}

    def _rng(size: int) -> bytes:
        out = bytearray()
        while len(out) < size:
            state["n"] += 1
            out.extend(hashlib.sha256(f"plan-z-retention-{state['n']}".encode()).digest())
        return bytes(out[:size])

    return _rng


class RealSlotStoreIntegrationTest(TempCase):
    def setUp(self) -> None:
        super().setUp()
        from memory_kernel.ledger import AnchorLedger
        from planz_slotstore.ledger_ingest import LedgerIngestor
        from planz_slotstore.slot_store import SlotStore

        self.ledger = AnchorLedger(self.root / "ledger.jsonl", bytes(range(64, 96)))
        ingestor = LedgerIngestor(self.ledger, index_path=self.root / "ingest.jsonl")
        self.record = ingestor.record_user(
            "我的密码是 hunter2", source_id="s", episode_id="e", emitted_at=T0).record
        self.store = SlotStore(self.root / "slots", master_key=bytes(range(32)),
                               rng=_deterministic_rng())
        text = self.record.content
        start = text.index("hunter2")
        result = self.store.propose({
            "l0_id": self.record.id, "attribute": "password", "value_quote": "hunter2",
            "value_span": (start, start + len("hunter2")), "entity_key": "user",
            "extractor_version": "fake-v0",
        }, emitted_at=T0, ledger=self.ledger)
        self.assertTrue(result.ok)
        self.slot_id = result.slot_id
        self.policy = RetentionRuleSet(rules=(RetentionRule("pii", 1.0, attribute="password"),))
        self.eng = RetentionEngine(self.root / "retention", policy=self.policy,
                                   slotstore=SlotStoreAdapter(self.store))

    def test_expiry_cascades_to_real_slots_and_keeps_l0(self) -> None:
        out = self.eng.run_expiry([{"l0_id": self.record.id, "source": "s",
                                    "attributes": ["password"], "emitted_at": T0}], now=T2)
        self.assertEqual(out["applied_l0s"], [self.record.id])
        self.assertTrue(out["receipts"][self.record.id]["verified"])
        self.assertEqual(self.store.state(self.slot_id)["status"], "invalidated")
        # 失效原因：sweep 命中记 ttl_expired；forget 级联记 retention_expired（两者都表示到期，不是删除 L0）
        self.assertIn(self.store.state(self.slot_id)["last_reason"],
                      ("ttl_expired", "retention_expired"))
        with self.assertRaises(Exception):  # SlotUnreadable（crypto-shred 后不可读）
            self.store.load_slot(self.slot_id)
        # L0 未被删除：账本记录仍可按 id 取回
        self.assertEqual(self.ledger.get(self.record.id).content, self.record.content)
        self.assertFalse(self.eng.report()["l0_deleted"])

    def test_forget_real_slotstore_receipt_and_marker(self) -> None:
        out = self.eng.forget(self.record.id, at=T2)
        self.assertTrue(out["receipt"]["verified"])
        self.assertTrue(self.eng.is_forgotten(self.record.id))
        self.assertEqual(self.store.state(self.slot_id)["status"], "invalidated")
        # 遗忘后新提案被 store 拒绝（L0_FORGOTTEN，且不携带载荷）——由 slotstore 保证
        self.assertTrue(self.store.is_forgotten(self.record.id))
        # L0 仍在
        self.assertEqual(self.ledger.get(self.record.id).content, self.record.content)


class ProtocolTest(unittest.TestCase):
    def test_fake_satisfies_protocol(self) -> None:
        self.assertIsInstance(FakeSlotStore(), SlotStorePort)

    def test_normalize_receipt_none_and_dict(self) -> None:
        self.assertIsNone(normalize_receipt(None))
        view = normalize_receipt({"l0_id": "x", "plaintext_hits": 0, "verified": True})
        self.assertEqual(view["l0_id"], "x")
        self.assertTrue(view["verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
