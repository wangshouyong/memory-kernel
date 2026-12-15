# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""本地 BGE-small dense 通道（ONNX，无网络、无下载）。

- 模型/tokenizer 路径与 sha256 来自 `dense-default-v2` 配置；**加载前再次校验 sha256**。
- 文档向量：优先使用注入的 `doc_vectors`（与 docs 同序），否则读配置里的 `model.doc_vectors` npz，
  数量必须与 docs 相等，否则 dense 通道降级为纯词面（fail-safe，不静默编造）。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PYLIBS = ROOT / "data/local/pylibs"


class DenseError(RuntimeError):
    """dense 通道不可用（模型缺失/校验失败/向量数量不匹配）。"""


def _ensure_tokenizers_path() -> None:
    if sys.path and str(PYLIBS) not in sys.path:
        sys.path.insert(0, str(PYLIBS))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_vectors_from_config(cfg: dict, expected_n: int) -> np.ndarray:
    vec_path = cfg["model"].get("doc_vectors")
    if not vec_path:
        raise DenseError("config.model.doc_vectors missing")
    p = Path(vec_path)
    if not p.is_file():
        raise DenseError("doc vectors not found: %s" % p)
    z = np.load(p)
    vecs = np.asarray(z["vecs"], dtype=np.float32)
    if vecs.shape[0] != expected_n:
        raise DenseError("doc vector count mismatch: cache=%d docs=%d" % (vecs.shape[0], expected_n))
    return vecs


class DenseEmbedder:
    """BGE-small ONNX 查询编码器（cls pooling + L2；doc 512 / query 64）。"""

    def __init__(self, cfg: dict, threads: int = 8) -> None:
        model = cfg["model"]
        self.model_path = Path(model["path"])
        self.tokenizer_path = self.model_path.parent / "tokenizer.json"
        self.max_len_query = int(model.get("max_len_query", 64))
        self.expected_sha256 = model["sha256"]
        self.threads = threads
        self._sess = None
        self._tok = None
        self._names: set[str] = set()

    def prewarm(self) -> None:
        if self._sess is not None:
            return
        if not self.model_path.is_file():
            raise DenseError("model not found (no download): %s" % self.model_path)
        if sha256_file(self.model_path) != self.expected_sha256:
            raise DenseError("model sha256 mismatch")
        _ensure_tokenizers_path()
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except Exception as exc:  # noqa: BLE001
            raise DenseError("onnxruntime/tokenizers unavailable: %s" % exc) from exc
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(self.model_path), sess_options=so,
                                          providers=["CPUExecutionProvider"])
        self._names = {i.name for i in self._sess.get_inputs()}
        self._tok = Tokenizer.from_file(str(self.tokenizer_path))
        self._tok.enable_truncation(max_length=self.max_len_query)
        self._tok.enable_padding(length=self.max_len_query)

    def encode(self, text: str) -> np.ndarray:
        self.prewarm()
        enc = self._tok.encode_batch([text])[0]
        feed = {"input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
        if "token_type_ids" in self._names:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
        out = np.asarray(self._sess.run(None, feed)[0])[:, 0, :][0]
        norm = float(np.linalg.norm(out))
        return out / (norm if norm > 1e-9 else 1.0)


def build_doc_vectors(docs: list[dict], cfg: dict, out_path: str | Path,
                      batch: int = 32, threads: int = 8) -> dict:
    """离线构建某快照的文档向量（生产日更用；不联网、需本地 ONNX）。"""
    _ensure_tokenizers_path()
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model = cfg["model"]
    model_path = Path(model["path"])
    if sha256_file(model_path) != model["sha256"]:
        raise DenseError("model sha256 mismatch")
    tok = Tokenizer.from_file(str(model_path.parent / "tokenizer.json"))
    tok.enable_truncation(max_length=int(model.get("max_len_doc", 512)))
    tok.enable_padding(length=int(model.get("max_len_doc", 512)))
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    dim = int(model.get("dim", 512))
    vecs = np.zeros((len(docs), dim), dtype=np.float32)
    for start in range(0, len(docs), batch):
        chunk = [d["content"] for d in docs[start:start + batch]]
        enc = tok.encode_batch(chunk)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(ids)
        out = np.asarray(sess.run(None, feed)[0])[:, 0, :]
        out = out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-9, None)
        vecs[start:start + len(chunk)] = out
    out = Path(out_path)
    np.savez_compressed(out, vecs=vecs, n=len(docs), max_len=int(model.get("max_len_doc", 512)))
    meta = {"path": str(out), "n": len(docs), "dim": dim}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    return meta
