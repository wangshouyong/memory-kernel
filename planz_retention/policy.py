# SPDX-License-Identifier: Apache-2.0
"""保留策略：按「租户 / 来源 / 属性」配置 TTL（确定性、可解释、失败显式）。

优先级（固定，写进文档与测试）：
1. 选择器**具体度** = 命中的选择器数量（tenant/source/attribute 各算 1）；
2. 同具体度按 `rule_id` 字典序（确定性，不依赖配置书写顺序）；
3. 无命中规则 → `default_ttl_days`（可为 None = 永久保留）。

语义：
* `ttl_days` 为 None → 该条目不受本策略过期（永久保留）；
* `ttl_days = 0` → 在 `emitted_at` 当刻即到期（合法，用于"立即遗忘"策略）；
* TTL 单位 = 天（float 允许，便于 0.5 天测试）；到期时刻 = `emitted_at + ttl_days`。
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

RETENTION_POLICY_VERSION = "ret-v1"

_ALLOWED_RULE_KEYS = {"rule_id", "ttl_days", "tenant", "source", "attribute"}


class PolicyError(ValueError):
    """策略配置非法（显式失败，不静默忽略）。"""


def _parse_ts(text: str) -> _dt.datetime:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"timestamp must be non-empty str, got {text!r}")
    raw = text.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = _dt.datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.timezone.utc)
    return parsed


def _fmt_ts(value: _dt.datetime) -> str:
    text = value.astimezone(_dt.timezone.utc).isoformat(timespec="microseconds")
    text = text.replace("+00:00", "Z")
    return text.replace(".000000Z", "Z")


def _check_ttl(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PolicyError(f"ttl_days must be a number or null, got {value!r}")
    if float(value) < 0:
        raise PolicyError(f"ttl_days must be >= 0, got {value!r}")
    return float(value)


def _check_selector(name: str, value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{name} selector must be a non-empty str or null, got {value!r}")
    return value.strip()


@dataclass(frozen=True)
class RetentionRule:
    rule_id: str
    ttl_days: Optional[float]
    tenant: Optional[str] = None
    source: Optional[str] = None
    attribute: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise PolicyError(f"rule_id must be a non-empty str, got {self.rule_id!r}")
        object.__setattr__(self, "ttl_days", _check_ttl(self.ttl_days))
        object.__setattr__(self, "tenant", _check_selector("tenant", self.tenant))
        object.__setattr__(self, "source", _check_selector("source", self.source))
        object.__setattr__(self, "attribute", _check_selector("attribute", self.attribute))

    @property
    def specificity(self) -> int:
        return sum(1 for x in (self.tenant, self.source, self.attribute) if x is not None)

    def matches(self, meta: Mapping[str, Any]) -> bool:
        for key, expected in (("tenant", self.tenant), ("source", self.source),
                              ("attribute", self.attribute)):
            if expected is None:
                continue
            if str(meta.get(key, "")) != expected:
                return False
        return True

    def to_dict(self) -> dict:
        return {"rule_id": self.rule_id, "ttl_days": self.ttl_days,
                "tenant": self.tenant, "source": self.source, "attribute": self.attribute}


@dataclass(frozen=True)
class RetentionRuleSet:
    """规则的不可变集合（排序后按优先级匹配）。"""

    rules: tuple[RetentionRule, ...] = ()
    default_ttl_days: Optional[float] = None
    policy_version: str = RETENTION_POLICY_VERSION

    def __post_init__(self) -> None:
        checked = tuple(self.rules)
        for rule in checked:
            if not isinstance(rule, RetentionRule):
                raise PolicyError(f"rule must be RetentionRule, got {type(rule)!r}")
        if len({r.rule_id for r in checked}) != len(checked):
            raise PolicyError("duplicate rule_id in retention rules")
        object.__setattr__(self, "rules", tuple(
            sorted(checked, key=lambda r: (-r.specificity, r.rule_id))))
        object.__setattr__(self, "default_ttl_days", _check_ttl(self.default_ttl_days))
        if not isinstance(self.policy_version, str) or not self.policy_version.strip():
            raise PolicyError(f"policy_version must be non-empty str, got {self.policy_version!r}")

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "RetentionRuleSet":
        if not isinstance(obj, Mapping):
            raise PolicyError(f"policy config must be a mapping, got {type(obj)!r}")
        unknown = set(obj) - {"rules", "default_ttl_days", "policy_version"}
        if unknown:
            raise PolicyError(f"unknown policy keys: {sorted(unknown)}")
        raw_rules = obj.get("rules", [])
        if not isinstance(raw_rules, list):
            raise PolicyError("rules must be a list")
        rules = []
        for i, raw in enumerate(raw_rules):
            if not isinstance(raw, Mapping):
                raise PolicyError(f"rule[{i}] must be a mapping")
            unknown = set(raw) - _ALLOWED_RULE_KEYS
            if unknown:
                raise PolicyError(f"rule[{i}] unknown keys: {sorted(unknown)}")
            if "ttl_days" not in raw:
                raise PolicyError(f"rule[{i}] missing ttl_days")
            rules.append(RetentionRule(
                rule_id=str(raw.get("rule_id") or f"rule-{i:03d}"),
                ttl_days=raw.get("ttl_days"),
                tenant=raw.get("tenant"), source=raw.get("source"),
                attribute=raw.get("attribute"),
            ))
        return cls(rules=tuple(rules), default_ttl_days=obj.get("default_ttl_days"),
                   policy_version=str(obj.get("policy_version") or RETENTION_POLICY_VERSION))

    @classmethod
    def from_json_file(cls, path: str) -> "RetentionRuleSet":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def matching_rule(self, meta: Mapping[str, Any]) -> Optional[RetentionRule]:
        for rule in self.rules:  # 已按 (-specificity, rule_id) 排序
            if rule.matches(meta):
                return rule
        return None

    def ttl_days(self, meta: Mapping[str, Any]) -> Optional[float]:
        rule = self.matching_rule(meta)
        return rule.ttl_days if rule is not None else self.default_ttl_days

    def expires_at(self, meta: Mapping[str, Any], emitted_at: str) -> Optional[str]:
        """返回 ISO-8601 到期时刻；无 TTL（永久保留）→ None。"""
        ttl = self.ttl_days(meta)
        if ttl is None:
            return None
        base = _parse_ts(emitted_at)
        return _fmt_ts(base + _dt.timedelta(days=ttl))

    def to_dict(self) -> dict:
        return {"policy_version": self.policy_version,
                "default_ttl_days": self.default_ttl_days,
                "rules": [r.to_dict() for r in self.rules]}
