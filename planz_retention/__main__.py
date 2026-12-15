# SPDX-License-Identifier: Apache-2.0
"""CLI：`python -m planz_retention <plan|expire|forget|report|verify-chain>`。

* `plan/expire` 读 rows JSONL（每行：`l0_id/source/tenant/attributes/emitted_at`，**无原文**）；
* `expire/forget` 需要槽存储（`--slotstore-root` + `--slotstore-key-hex`）；
* 所有时间显式传入（`--now/--at`），配置文件 `--policy`；输出 JSON（stdout）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adapter import SlotStoreAdapter
from .engine import RetentionEngine
from .policy import RetentionRuleSet


def _load_rows(path: str) -> list[dict]:
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise SystemExit(f"{path}:{line_no}: row must be an object")
        rows.append(row)
    return rows


def _engine(args, *, need_store: bool) -> RetentionEngine:
    policy = (RetentionRuleSet.from_json_file(args.policy) if args.policy
              else RetentionRuleSet())
    adapter = None
    if args.slotstore_root:
        from planz_slotstore.slot_store import SlotStore  # 延迟导入（仅生产/集成时）
        store = SlotStore(Path(args.slotstore_root),
                          master_key=bytes.fromhex(args.slotstore_key_hex),
                          tenant_id=args.tenant)
        adapter = SlotStoreAdapter(store, tenant_id=args.tenant)
    elif need_store:
        raise SystemExit("this command needs --slotstore-root/--slotstore-key-hex")
    return RetentionEngine(args.state_dir, policy=policy, slotstore=adapter,
                           tenant_id=args.tenant)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="planz_retention",
                                 description="Plan Z retention/TTL/forget engine（不删除 L0）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--state-dir", required=True)
        p.add_argument("--policy")
        p.add_argument("--tenant")
        p.add_argument("--slotstore-root")
        p.add_argument("--slotstore-key-hex")

    p = sub.add_parser("plan"); _common(p)
    p.add_argument("--rows", required=True)
    p.add_argument("--now", required=True)

    p = sub.add_parser("expire"); _common(p)
    p.add_argument("--rows", required=True)
    p.add_argument("--now", required=True)

    p = sub.add_parser("forget"); _common(p)
    p.add_argument("--l0-id", required=True)
    p.add_argument("--at", required=True)
    p.add_argument("--reason", default="user_request")

    p = sub.add_parser("report"); _common(p)
    p = sub.add_parser("verify-chain"); _common(p)

    args = ap.parse_args(argv)
    if args.cmd == "plan":
        eng = _engine(args, need_store=False)
        out = eng.plan_expiry(_load_rows(args.rows), now=args.now)
    elif args.cmd == "expire":
        eng = _engine(args, need_store=True)
        out = eng.run_expiry(_load_rows(args.rows), now=args.now)
    elif args.cmd == "forget":
        eng = _engine(args, need_store=True)
        out = eng.forget(args.l0_id, at=args.at, reason=args.reason)
    elif args.cmd == "report":
        eng = _engine(args, need_store=False)
        out = eng.report()
    else:
        eng = _engine(args, need_store=False)
        out = eng.verify_chain()
    json.dump(out, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0 if (args.cmd != "verify-chain" or out.get("ok")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
