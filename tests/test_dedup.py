# SPDX-License-Identifier: Apache-2.0
"""去重/合并/冲突决策 v0 单测（internal-task-internal-task）。纯 stdlib、无网络、无模型、无真实数据。"""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from planz_dedup import (DEDUP_CONTRACT_VERSION, Candidate, Decision, DecisionLog,
                         candidates_from_anchor_records, candidates_from_slots,
                         conflict_stats, decide, dedup, emit_events, verify_chain)
from planz_dedup.log import ChainBroken  # noqa: E402

PROX = 300.0


def cand(cid, content=None, subject="u1", attribute="tool", value="", trust="verified_source",
         authority="owner", ts=1000.0, **kw):
    if content is None:
        content = f"c-{cid}"
    return Candidate(candidate_id=cid, content=content, subject=subject, attribute=attribute,
                     value_norm=value, trust=trust, authority=authority, ts=ts, **kw)


class ModelValidationTest(unittest.TestCase):
    def test_bad_fields_rejected(self):
        with self.assertRaises(ValueError):
            Candidate(candidate_id="", content="x")
        with self.assertRaises(ValueError):
            Candidate(candidate_id="a", content=123)
        with self.assertRaises(ValueError):
            Candidate(candidate_id="a", content="x", trust="robot")
        with self.assertRaises(ValueError):
            Candidate(candidate_id="a", content="x", authority="god")
        with self.assertRaises(ValueError):
            Candidate(candidate_id="a", content="x", ts=-1)
        with self.assertRaises(ValueError):
            Candidate(candidate_id="a", content="x", ts="1000")

    def test_decision_validation(self):
        with self.assertRaises(ValueError):
            Decision(decision="maybe", reason="x", old_id="1", new_id="2")
        with self.assertRaises(ValueError):
            Decision(decision="merge", reason="x", old_id="1", new_id="2", confidence=1.5)

    def test_content_hash_is_nfc_and_domain_separated(self):
        a = Candidate(candidate_id="a", content="e\u0301")      # e + combining acute
        b = Candidate(candidate_id="b", content="\u00e9")       # é (NFC)
        self.assertEqual(a.content_hash, b.content_hash)
        self.assertNotEqual(Candidate(candidate_id="a", content="x").content_hash,
                            Candidate(candidate_id="a", content="y").content_hash)


class ExactDuplicateTest(unittest.TestCase):
    def test_exact_duplicate_merges(self):
        d = decide(cand("a", content="同一条原文", value="v1"),
                   cand("b", content="同一条原文", value="v2"))
        self.assertEqual(d.decision, "merge")
        self.assertEqual(d.reason, "exact_duplicate")
        self.assertEqual(d.confidence, 1.0)

    def test_exact_duplicate_across_fact_keys_still_merges(self):
        d = decide(cand("a", content="同一句", subject="s1", attribute="a"),
                   cand("b", content="同一句", subject="s2", attribute="b"))
        self.assertEqual(d.decision, "merge")
        self.assertEqual(d.reason, "exact_duplicate")

    def test_same_fact_same_value_merges(self):
        d = decide(cand("a", value="Docker"), cand("b", value="Docker", content="另一句表达", ts=9999))
        self.assertEqual(d.decision, "merge")
        self.assertEqual(d.reason, "same_value")
        self.assertTrue(0 < d.confidence < 1.0)

    def test_unrelated_fact_is_not_conflict(self):
        d = decide(cand("a", attribute="tool", value="x"),
                   cand("b", attribute="color", value="y"))
        self.assertEqual(d.decision, "keep_new")
        self.assertEqual(d.reason, "unrelated_fact")
        self.assertFalse(d.is_conflict)


class TrustRuleTest(unittest.TestCase):
    def test_low_trust_cannot_override_high_trust(self):
        d = decide(cand("a", trust="verified_source", value="苹果"),
                   cand("b", trust="unknown", value="华为", ts=999999))
        self.assertEqual(d.decision, "keep_old")
        self.assertEqual(d.reason, "trust_lower_cannot_override")
        self.assertTrue(d.is_conflict)

    def test_high_trust_overrides_low_trust(self):
        d = decide(cand("a", trust="unknown", value="苹果"),
                   cand("b", trust="verified_source", value="华为"))
        self.assertEqual(d.decision, "keep_new")
        self.assertEqual(d.reason, "trust_higher")

    def test_trust_beats_recency(self):
        # 低 trust 即使更晚也不能覆盖高 trust
        d = decide(cand("a", trust="agent_claim", value="A", ts=1.0),
                   cand("b", trust="unknown", value="B", ts=1e9))
        self.assertEqual(d.decision, "keep_old")


class AuthorityRuleTest(unittest.TestCase):
    def test_owner_beats_authorized(self):
        d = decide(cand("a", authority="authorized", value="A"),
                   cand("b", authority="owner", value="B"))
        self.assertEqual(d.decision, "keep_new")
        self.assertEqual(d.reason, "authority_higher")

    def test_authorized_cannot_override_owner(self):
        d = decide(cand("a", authority="owner", value="A"),
                   cand("b", authority="authorized", value="B", ts=999999))
        self.assertEqual(d.decision, "keep_old")
        self.assertEqual(d.reason, "authority_lower_cannot_override")

    def test_unknown_authority_loses(self):
        d = decide(cand("a", authority="owner", value="A"),
                   cand("b", authority="unknown", value="B"))
        self.assertEqual(d.decision, "keep_old")


class TimeRuleTest(unittest.TestCase):
    def test_missing_ts_is_unresolved(self):
        d = decide(cand("a", value="A", ts=None), cand("b", value="B", ts=100.0))
        self.assertEqual(d.decision, "unresolved")
        self.assertEqual(d.reason, "time_unknown")
        self.assertEqual(d.confidence, 0.0)

    def test_equal_ts_is_unresolved(self):
        d = decide(cand("a", value="A", ts=500.0), cand("b", value="B", ts=500.0))
        self.assertEqual(d.decision, "unresolved")
        self.assertEqual(d.reason, "time_equal")

    def test_within_proximity_is_unresolved_boundary_inclusive(self):
        for delta in (-PROX, -1.0, 0.5, 1.0, PROX):
            d = decide(cand("a", value="A", ts=1000.0),
                       cand("b", value="B", ts=1000.0 + delta), time_proximity_s=PROX)
            self.assertEqual(d.decision, "unresolved", delta)
            self.assertEqual(d.reason, "time_proximity", delta)

    def test_newer_outside_proximity_keeps_new(self):
        d = decide(cand("a", value="A", ts=1000.0),
                   cand("b", value="B", ts=1000.0 + PROX + 1), time_proximity_s=PROX)
        self.assertEqual(d.decision, "keep_new")
        self.assertEqual(d.reason, "time_newer")
        self.assertEqual(d.evidence["delta_s"], PROX + 1)

    def test_older_outside_proximity_keeps_old(self):
        d = decide(cand("a", value="A", ts=1000.0),
                   cand("b", value="B", ts=1000.0 - PROX - 1), time_proximity_s=PROX)
        self.assertEqual(d.decision, "keep_old")
        self.assertEqual(d.reason, "time_newer")

    def test_bad_proximity_rejected(self):
        with self.assertRaises(ValueError):
            decide(cand("a", value="A"), cand("b", value="B"), time_proximity_s=-1)

    def test_same_candidate_id_rejected(self):
        c = cand("a", value="A")
        with self.assertRaises(ValueError):
            decide(c, c)


class BatchTest(unittest.TestCase):
    def test_group_fold_winner_and_lists(self):
        rows = [
            cand("a", content="c-a", value="A", ts=1000.0),
            cand("b", content="c-b", value="A", ts=1100.0),      # same value -> merge
            cand("c", content="c-c", value="B", ts=1200.0),      # within proximity -> unresolved
            cand("d", content="c-d", value="C", ts=2000.0),      # outside -> keep_new
        ]
        res = dedup(rows, time_proximity_s=PROX)
        self.assertEqual(tuple(d.decision for d in res.decisions), ("merge", "unresolved", "keep_new"))
        g = res.groups[("u1", "tool")]
        self.assertEqual(g.winner_id, "d")
        self.assertEqual(g.merged_ids, ("b",))
        self.assertEqual(g.unresolved_ids, ("c",))
        self.assertTrue(g.conflict)

    def test_unresolved_not_silently_later(self):
        res = dedup([cand("a", value="A", ts=1000.0), cand("b", value="B", ts=1010.0)],
                    time_proximity_s=PROX)
        self.assertEqual(res.decisions[0].decision, "unresolved")
        self.assertEqual(res.groups[("u1", "tool")].winner_id, "a")

    def test_multiple_facts_separate_groups(self):
        res = dedup([cand("a", attribute="tool", value="A"),
                     cand("b", attribute="tool", value="A"),
                     cand("c", attribute="color", value="红")])
        self.assertEqual(len(res.groups), 2)
        # tool 组内 a/b 同值 → 1 条决策；color 组只有一条候选，不产生成对决策
        self.assertEqual(len(res.decisions), 1)
        self.assertEqual(res.decisions[0].reason, "same_value")

    def test_deterministic(self):
        rows = [cand("a", content="x", value="A", ts=1000.0),
                cand("b", content="y", value="B", ts=1200.0),
                cand("c", content="x", value="z", ts=1500.0, trust="unknown")]
        r1 = dedup(rows).to_dict()
        r2 = dedup(rows).to_dict()
        self.assertEqual(json.dumps(r1, ensure_ascii=False, sort_keys=True),
                         json.dumps(r2, ensure_ascii=False, sort_keys=True))

    def test_empty_batch(self):
        res = dedup([])
        self.assertEqual(res.decisions, ())
        self.assertEqual(res.groups, {})


class DecisionLogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "dedup_events.jsonl")
        self.d = decide(cand("a", value="A", ts=1000.0), cand("b", value="B", ts=2000.0))

    def tearDown(self):
        self.tmp.cleanup()

    def test_append_and_chain(self):
        log = DecisionLog(self.path)
        log.append(self.d, emitted_at="2026-11-14T02:00:00+08:00")
        log.append(decide(cand("c", value="C", ts=1000.0), cand("d", value="D", ts=1010.0)),
                   emitted_at="2026-11-14T02:00:01+08:00")
        self.assertEqual(len(log), 2)
        self.assertTrue(log.verify_chain())
        self.assertEqual(log.head_hash, log.events()[-1]["event_hash"])

    def test_idempotent_append_same_decision(self):
        log = DecisionLog(self.path)
        e1 = log.append(self.d, emitted_at="T1")
        e2 = log.append(self.d, emitted_at="T2")
        self.assertFalse(e1["idempotent"])
        self.assertTrue(e2["idempotent"])
        self.assertEqual(len(log), 1)

    def test_reopen_persists_and_chain_ok(self):
        log = DecisionLog(self.path)
        for i in range(3):
            log.append(decide(cand(f"a{i}", value="A", ts=1000.0),
                              cand(f"b{i}", value="B", ts=2000.0)), emitted_at=f"T{i}")
        log2 = DecisionLog(self.path)
        self.assertEqual(len(log2), 3)
        self.assertTrue(log2.verify_chain())
        self.assertEqual(log.head_hash, log2.head_hash)

    def test_tamper_detected(self):
        log = DecisionLog(self.path)
        log.append(self.d, emitted_at="T1")
        with open(self.path, encoding="utf-8") as fh:
            events = [json.loads(l) for l in fh if l.strip()]
        events[0]["decision"] = "keep_old"          # 篡改
        with open(self.path, "w", encoding="utf-8") as fh:
            for ev in events:
                fh.write(json.dumps(ev, ensure_ascii=False, sort_keys=True) + "\n")
        with self.assertRaises(ChainBroken):
            DecisionLog(self.path).verify_chain()

    def test_chain_detects_predecessor_break(self):
        log = DecisionLog()
        log.append(self.d, emitted_at="T1")
        log.append(decide(cand("c", value="C"), cand("d", value="D", ts=9999)),
                   emitted_at="T2")
        events = [dict(e) for e in log.events()]
        events[1]["prev_event_hash"] = "0" * 64
        with self.assertRaises(ChainBroken):
            verify_chain(events)

    def test_deterministic_bytes(self):
        log_a = DecisionLog()
        log_b = DecisionLog()
        decisions = [self.d, decide(cand("x", value="X"), cand("y", value="Y", ts=5555))]
        for dec in decisions:
            log_a.append(dec, emitted_at="2026-11-14T02:00:00+08:00")
            log_b.append(dec, emitted_at="2026-11-14T02:00:00+08:00")
        self.assertEqual(log_a.canon_bytes(), log_b.canon_bytes())

    def test_append_only_file_prefix_stable(self):
        log = DecisionLog(self.path)
        log.append(self.d, emitted_at="T1")
        with open(self.path, encoding="utf-8") as fh:
            first_line = fh.readline()
        log.append(decide(cand("c", value="C"), cand("d", value="D", ts=9999)),
                   emitted_at="T2")
        with open(self.path, encoding="utf-8") as fh:
            self.assertEqual(fh.readline(), first_line)

    def test_export_and_reverify(self):
        log = DecisionLog(self.path)
        log.append(self.d, emitted_at="T1")
        export_path = os.path.join(self.tmp.name, "export.jsonl")
        log.dump(export_path)
        exported = [json.loads(l) for l in open(export_path, encoding="utf-8") if l.strip()]
        self.assertTrue(verify_chain(exported))


class AdapterTest(unittest.TestCase):
    @dataclass
    class FakeRecord:
        id: str
        content: str
        speaker: str = "user"
        source_id: str = "s1"
        episode_id: str = "e1"
        turn_index: int = 1

    def test_anchor_records_readonly_and_rules(self):
        rec = self.FakeRecord(id="l0-1", content="示例设备编号 ABC00000001")
        snapshot = (rec.id, rec.content, rec.speaker)
        cands = candidates_from_anchor_records([rec], ts_by_id={"l0-1": 1000.0})
        self.assertEqual((rec.id, rec.content, rec.speaker), snapshot)  # 不改 L0
        self.assertEqual(cands[0].candidate_id, "l0-1")
        self.assertEqual(cands[0].trust, "verified_source")
        self.assertEqual(cands[0].subject, "user")

    def test_l0_duplicates_merge_but_content_conflicts_unresolved(self):
        recs = [self.FakeRecord(id="l0-1", content="同一句"),
                self.FakeRecord(id="l0-2", content="同一句"),
                self.FakeRecord(id="l0-3", content="不同句")]
        cands = candidates_from_anchor_records(recs, ts_by_id={"l0-1": 1.0, "l0-2": 2.0, "l0-3": 3.0})
        res = dedup(cands)
        decisions = {d.reason: d.decision for d in res.decisions}
        self.assertEqual(decisions["exact_duplicate"], "merge")
        # L0 级没有事实键 -> 不同内容不臆造冲突依据，落 unresolved（同一 speaker 组）
        self.assertIn("time_proximity", decisions)

    def test_slot_adapter(self):
        @dataclass
        class FakeSlot:
            slot_id: str
            attribute: str = "tool_inventory"
            value_quote: str = "Docker"
            l0_id: str = "l0-1"
            l0_hash: str = "h1"

        cands = candidates_from_slots(
            [FakeSlot(slot_id="s1"), FakeSlot(slot_id="s2")],
            subject_by_slot={"s1": "u1", "s2": "u1"},
            ts_by_slot={"s1": 1000.0, "s2": 2000.0})
        self.assertEqual(cands[0].key, ("u1", "tool_inventory"))
        self.assertEqual(cands[0].value_norm, "Docker")
        res = dedup(cands)
        self.assertEqual(res.decisions[0].reason, "exact_duplicate")

    def test_emit_events_to_log(self):
        recs = [self.FakeRecord(id=f"l0-{i}", content=f"句{i}") for i in range(3)]
        batch = dedup(candidates_from_anchor_records(recs, ts_by_id={f"l0-{i}": i * 1000.0 for i in range(3)}))
        log = DecisionLog()
        written = emit_events(batch, log, emitted_at="T1")
        self.assertEqual(len(written), len(batch.decisions))
        self.assertTrue(log.verify_chain())


class StatsTest(unittest.TestCase):
    def test_stats_counts(self):
        res = dedup([cand("a", content="c1", value="A", ts=1000.0),
                     cand("b", content="c2", value="B", ts=1010.0),     # unresolved
                     cand("c", content="c3", value="C", ts=5000.0)])     # keep_new
        stats = conflict_stats(res)
        self.assertEqual(stats["n_decisions"], 2)
        self.assertEqual(stats["n_groups"], 1)
        self.assertEqual(stats["unresolved"], 1)
        self.assertEqual(stats["conflicts"], 2)
        self.assertEqual(stats["keep_new"], 1)
        self.assertEqual(stats["by_key"]["u1|tool"], 2)
        self.assertEqual(stats["unresolved_groups"], ["u1|tool"])


class IsolationTest(unittest.TestCase):
    def test_package_imports_stdlib_only(self):
        here = os.path.join(ROOT, "planz_dedup")
        stdlib = set(sys.stdlib_module_names)
        bad = []
        for name in sorted(os.listdir(here)):
            if not name.endswith(".py"):
                continue
            with open(os.path.join(here, name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        top = a.name.split(".")[0]
                        if top not in stdlib:
                            bad.append((name, a.name))
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        continue
                    top = (node.module or "").split(".")[0]
                    if top and top not in stdlib and top != "planz_dedup":
                        bad.append((name, node.module))
        self.assertEqual(bad, [], f"planz_dedup 出现非标准库导入: {bad}")

    def test_contract_version_pinned(self):
        self.assertEqual(DEDUP_CONTRACT_VERSION, "planz-dedup-v0.2")


if __name__ == "__main__":
    unittest.main()
