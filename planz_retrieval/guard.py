# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""偏好守卫（确定性词典，规则来自 `dense_default_config.json` 的 `preference_guard`）。"""
from __future__ import annotations


def guard_hit(question: str, cfg: dict) -> bool:
    if not isinstance(question, str) or not question:
        return False
    return any(word in question for word in cfg["preference_guard"]["lexicon"])


def guard_meta(cfg: dict) -> dict:
    guard = cfg["preference_guard"]
    return {"variant": guard.get("variant", "L2"),
            "action": guard.get("action", {}).get("type", "downweight"),
            "w_dense_guard_hit": float(guard.get("action", {}).get("w_dense", 0.25))}
