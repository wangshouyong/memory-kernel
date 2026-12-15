# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""配置加载与校验：`dense-default-v2`（条件默认开）。

配置来源：`data/local/eval/dense_default_config.json`（或 `PLANZ_DENSE_CONFIG` 环境变量）。
校验项：必需字段、融合类型、模型文件 sha256（与配置一致）、guard 结构。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "data/local/eval/dense_default_config.json"
ENV_CONFIG = "PLANZ_DENSE_CONFIG"
ENV_DENSE = "PLANZ_DENSE"


class ConfigError(RuntimeError):
    """配置缺失/非法，或模型 sha256 校验失败。"""


def config_path(path: str | os.PathLike | None = None) -> Path:
    return Path(path or os.environ.get(ENV_CONFIG) or DEFAULT_CONFIG)


def load_config(path: str | os.PathLike | None = None, *, verify_model_sha: bool = True) -> dict:
    p = config_path(path)
    if not p.is_file():
        raise ConfigError(f"dense config not found: {p}")
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"dense config is not valid JSON: {p}: {exc}") from exc
    for key in ("config_version", "decision", "preference_guard", "model", "fusion"):
        if key not in cfg:
            raise ConfigError(f"dense config missing required key: {key}")
    guard = cfg["preference_guard"]
    if guard.get("type") != "deterministic_lexicon" or not isinstance(guard.get("lexicon"), list):
        raise ConfigError("preference_guard must be deterministic_lexicon with lexicon list")
    if not guard["lexicon"] or not all(isinstance(w, str) and w for w in guard["lexicon"]):
        raise ConfigError("preference_guard.lexicon must be a non-empty list of strings")
    fusion = cfg["fusion"]
    if fusion.get("type") != "rank_rrf":
        raise ConfigError("fusion.type must be rank_rrf")
    if int(fusion.get("rrf_k", 0)) <= 0:
        raise ConfigError("fusion.rrf_k must be a positive integer")
    model = cfg["model"]
    if not model.get("path") or not model.get("sha256"):
        raise ConfigError("model.path / model.sha256 required")
    if verify_model_sha:
        verify_model(model)
    if cfg["decision"] not in ("conditional_default_on", "default_on"):
        raise ConfigError(f"unsupported decision: {cfg['decision']}")
    return cfg


def verify_model(model: dict) -> None:
    p = Path(model["path"])
    if not p.is_file():
        raise ConfigError(f"dense model not found (no download allowed): {p}")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != model["sha256"]:
        raise ConfigError(
            "dense model sha256 mismatch: config=%s actual=%s" % (model["sha256"][:16], digest[:16]))


def guard_version(cfg: dict) -> str:
    guard = cfg["preference_guard"]
    canonical = json.dumps({"lexicon": sorted(set(guard["lexicon"])),
                            "action": guard["action"]}, ensure_ascii=False, sort_keys=True)
    return "guard-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def dense_model_version(cfg: dict) -> str:
    m = cfg["model"]
    return "%s@%s#%s" % (m.get("name", "dense"), m.get("max_len_doc", "?"), m["sha256"][:12])


def config_sha256(path: str | os.PathLike | None = None) -> str:
    p = config_path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dense_flag_default_on() -> bool:
    """`PLANZ_DENSE` 默认开；off/0/false/no 关闭（回退纯词面）。"""
    raw = os.environ.get(ENV_DENSE, "").strip().lower()
    if raw in ("off", "0", "false", "no", "disabled"):
        return False
    return True
