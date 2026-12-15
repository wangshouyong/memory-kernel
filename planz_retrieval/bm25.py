# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""bigram-only BM25（与 `internal corpus` 的分词/参数一致）。

- 分词 `tok_lex`：小写；ASCII 词 len>1；CJK 连续串取 bigram（单字串取单字）。
- BM25：k1=1.2，b=0.75（与既有产物一致）。
- `idf_version`：`idf-<yyyymmdd>-<sha8>`（语料+参数摘要；日期取 `PLANZ_IDF_DATE`，缺省当天 UTC）。
  SPEC §13 要求检索结果携带 IDF 版本；生产按日更批次设置该环境变量。
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone

K1 = 1.2
B = 0.75

_ASCII = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


def tok_lex(text: str) -> list[str]:
    text = (text or "").lower()
    out = [w for w in _ASCII.findall(text) if len(w) > 1]
    for run in _CJK_RUN.findall(text):
        out.extend(run[i:i + 2] for i in range(max(1, len(run) - 1)))
    return out


def compute_idf_version(texts: list[str], k1: float = K1, b: float = B) -> str:
    digest = hashlib.sha256(("|".join(texts) + "|k1=%s|b=%s" % (k1, b)).encode("utf-8")).hexdigest()[:8]
    date = os.environ.get("PLANZ_IDF_DATE") or datetime.now(timezone.utc).strftime("%Y%m%d")
    return "idf-%s-%s" % (date, digest)


class BigramBM25:
    def __init__(self) -> None:
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.dl: list[int] = []
        self.n = 0
        self.avgdl = 0.0
        self.df: Counter[str] = Counter()

    def fit(self, texts: list[str]) -> "BigramBM25":
        token_lists = [tok_lex(t) for t in texts]
        self.dl = [len(t) for t in token_lists]
        self.n = len(token_lists)
        self.avgdl = (sum(self.dl) / self.n) if self.n else 0.0
        tmp: dict[str, list[tuple[int, int]]] = {}
        for doc, toks in enumerate(token_lists):
            for term, tf in Counter(toks).items():
                tmp.setdefault(term, []).append((doc, tf))
        self.postings = tmp
        self.df = Counter({t: len(p) for t, p in tmp.items()})
        return self

    def add(self, texts: list[str]) -> "BigramBM25":
        """增量加入文档（不重建整库）：只追加倒排项并更新 n/avgdl/df。

        internal-task 延迟改造：8,000 文档全量 `fit` 实测 180ms；账本每轮只多 1–2 条，
        追加路径必须是 O(新增) 而不是 O(全库)。
        """
        if not texts:
            return self
        base = self.n
        token_lists = [tok_lex(t) for t in texts]
        self.dl.extend(len(t) for t in token_lists)
        self.n = len(self.dl)
        self.avgdl = (sum(self.dl) / self.n) if self.n else 0.0
        for offset, toks in enumerate(token_lists):
            doc = base + offset
            for term, tf in Counter(toks).items():
                self.postings.setdefault(term, []).append((doc, tf))
                self.df[term] += 1
        return self

    def scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self.dl)
        for term, qtf in Counter(query_tokens).items():
            post = self.postings.get(term)
            if not post:
                continue
            d = self.df.get(term, 0)
            if d <= 0:
                continue
            idf = math.log(1.0 + (self.n - d + 0.5) / (d + 0.5))
            for doc, tf in post:
                norm = K1 * (1.0 - B + B * (self.dl[doc] / self.avgdl)) if self.avgdl else K1
                scores[doc] += idf * (tf * (K1 + 1.0)) / (tf + norm)
        return scores
