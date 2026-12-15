# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""私有语料快照加载（仅本地；不联网、不外发）。

文档顺序必须与离线 dense 向量缓存一致：session_id 升序、会话内 message 顺序、仅非空 text。
doc_id = "<session_id>:<message_i>"（生产接入 planz_api 时按注入记录构造，可换成记录 id）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = ROOT / "data/local/clean/sessions.jsonl"


def load_private_corpus(path: str | Path | None = None) -> list[dict]:
    p = Path(path or DEFAULT_CORPUS)
    if not p.is_file():
        raise FileNotFoundError("private corpus not found (local only): %s" % p)
    sessions: dict[str, list[dict]] = {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            sessions[o["session_id"]] = o["messages"]
    docs = []
    for sid in sorted(sessions):
        for m in sessions[sid]:
            text = (m.get("text") or "").strip()
            if not text:
                continue
            docs.append({"doc_id": "%s:%s" % (sid, m.get("i", 0)), "content": text,
                         "session_id": sid})
    return docs


def load_private_corpus_with_vectors(cfg: dict, path: str | Path | None = None):
    """返回 (docs, vecs)；向量数量必须等于文档数，否则抛错（生产禁止静默错序）。"""
    docs = load_private_corpus(path)
    from .dense import load_vectors_from_config
    vecs = load_vectors_from_config(cfg, expected_n=len(docs))
    return docs, np.asarray(vecs, dtype=np.float32)


class DocsFromRecords:
    """把 planz_api / 账本记录适配成检索文档（duck-typed：只要 .id/.content）。"""

    def __init__(self, records) -> None:
        self.records = list(records)
        self.docs = [{"doc_id": r.id, "content": r.content} for r in self.records
                     if getattr(r, "content", "") is not None]
        self.lookup = {r.id: r for r in self.records}
