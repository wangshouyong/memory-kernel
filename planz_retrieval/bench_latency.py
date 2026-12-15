# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""单查询延迟基准（生产预算实测；本地私有语料 + 本地 ONNX，不联网）。

用法：
  $PY -m planz_retrieval.bench_latency [--repeat 40] [--out data/local/eval/planz_retrieval_latency.json]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 固定、无隐私的压测问句（命中/不命中偏好守卫各一半）
QUERIES = [
    "现在的方案是什么？",
    "现在的进度和结论是什么？",
    "之前提过的那个方案，现在进展是什么？",
    "跨会话之前聊过的事，现在结论是什么？",
    "我还需要确认哪版数据？",
    "这块的负责人现在是谁？",
    "我更喜欢哪种方案？",
    "我平时习惯用什么工具？",
    "我对预算有什么要求？",
    "我更倾向哪种做法？",
]


def pctl(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def run(mode: str, repeat: int, out: Path | None) -> dict:
    from planz_retrieval import (build_retriever, dense_flag_default_on, load_config,
                                 load_private_corpus_with_vectors)

    cfg = load_config()
    docs, vecs = load_private_corpus_with_vectors(cfg)
    enabled = (mode == "dense")
    t0 = time.perf_counter()
    searcher = build_retriever(docs, doc_vectors=vecs if enabled else None,
                               dense_enabled=enabled, verify_sha=True, prewarm=True)
    prewarm_ms = round((time.perf_counter() - t0) * 1000, 1)
    times, comps = [], {"lexical": [], "dense_encode": [], "dense_cosine": [], "fusion": []}
    for _ in range(repeat):
        for q in QUERIES:
            t = time.perf_counter()
            res = searcher.search(q, 10)
            times.append((time.perf_counter() - t) * 1000)
            for k in comps:
                if k in res["meta"].get("latency_ms", {}):
                    comps[k].append(res["meta"]["latency_ms"][k])
    result = {
        "mode": mode,
        "flag_default_on": dense_flag_default_on(),
        "config_version": cfg.get("config_version"),
        "corpus_size": len(docs),
        "repeat_queries": len(QUERIES) * repeat,
        "prewarm_ms": prewarm_ms,
        "query_p50_ms": round(pctl(times, 0.5), 2),
        "query_p95_ms": round(pctl(times, 0.95), 2),
        "query_mean_ms": round(statistics.mean(times), 2),
        "components_p50_ms": {k: round(pctl(v, 0.5), 2) for k, v in comps.items() if v},
        "components_p95_ms": {k: round(pctl(v, 0.95), 2) for k, v in comps.items() if v},
        "meta_versions": {k: res["meta"].get(k) for k in
                          ("config_version", "dense_model_version", "guard_version", "idf_version")},
    }
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print("wrote", out)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=40)
    ap.add_argument("--mode", choices=["dense", "lexical"], default="dense")
    ap.add_argument("--out", default=str(ROOT / "data/local/eval/planz_retrieval_latency.json"))
    a = ap.parse_args()
    run(a.mode, a.repeat, Path(a.out) if a.out else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
