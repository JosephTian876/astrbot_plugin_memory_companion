"""Summary provider circuit-breaker guards, daily token/call budgets, and quota/transient classifiers."""
from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime
from typing import Any

from ..astrbot_compat import logger
from ..circuit_breakers import SummaryProviderCircuitBreaker
from ..local_time import local_tz
from ..models import clean_text
from ..summarizer import SummaryFormatError


class ServiceSummaryGuardsMixin:
    """Cross-session summary circuit breaker, daily budget guardrails, and structured error classifiers."""

    _SUMMARY_USAGE_TASKS = ("memory_summary", "memory_summary_repair")
    _SUMMARY_QUOTA_BILLING_CODES = frozenset({
        "insufficient_quota",
        "insufficient_balance",
        "billing_hard_limit_reached",
        "billing_not_active",
        "credit_balance_too_low",
        "quota_exceeded",
        "payment_required",
        "account_deactivated",
    })
    _SUMMARY_QUOTA_BILLING_ASCII_MARKERS = (
        "payment required",
        "payment_required",
        "insufficient_quota",
        "insufficient quota",
        "insufficient_balance",
        "insufficient balance",
        "billing_hard_limit",
        "billing hard limit",
        "credit_balance_too_low",
        "credit balance is too low",
        "exceeded your current quota",
        "quota_exceeded",
        "quota exceeded",
        "out of credits",
    )
    _SUMMARY_HTTP_402_RE = re.compile(
        r"(?:http(?:/\d(?:\.\d)?)?\s+402\b|status(?:_code)?\s*[=:]\s*402\b|"
        r"(?:error\s+)?code\s*[=:]\s*402\b|\b402\s+payment\s+required\b|\[402\]|(?:^|:\s*)402(?:\s|$|[-:]))",
        re.IGNORECASE,
    )

    def _configured_summary_circuit_breaker(self) -> SummaryProviderCircuitBreaker:
        cfg = getattr(self, "config", None)
        threshold = (
            cfg.int(
                "memory_summary.failure_circuit_threshold",
                SummaryProviderCircuitBreaker.DEFAULT_FAILURE_THRESHOLD,
            )
            if cfg is not None
            else SummaryProviderCircuitBreaker.DEFAULT_FAILURE_THRESHOLD
        )
        if threshold < 0:
            threshold = SummaryProviderCircuitBreaker.DEFAULT_FAILURE_THRESHOLD
        breaker = self.__dict__.get("_summary_circuit_breaker")
        if not isinstance(breaker, SummaryProviderCircuitBreaker):
            breaker = SummaryProviderCircuitBreaker(
                failure_threshold=threshold,
                cooldown_seconds=SummaryProviderCircuitBreaker.DEFAULT_COOLDOWN_SECONDS,
                max_cooldown_seconds=SummaryProviderCircuitBreaker.DEFAULT_MAX_COOLDOWN_SECONDS,
                backoff_factor=SummaryProviderCircuitBreaker.DEFAULT_BACKOFF_FACTOR,
            )
            self._summary_circuit_breaker = breaker
        else:
            breaker.configure(
                failure_threshold=threshold,
                cooldown_seconds=SummaryProviderCircuitBreaker.DEFAULT_COOLDOWN_SECONDS,
                max_cooldown_seconds=SummaryProviderCircuitBreaker.DEFAULT_MAX_COOLDOWN_SECONDS,
            )
        return breaker

    def _summary_circuit_breaker_snapshot(self, *, now: float | None = None) -> dict[str, Any]:
        breaker = self._configured_summary_circuit_breaker()
        return breaker.status_snapshot(now=now)

    def _log_summary_guard_warning(
        self,
        key: str,
        message: str,
        *args: Any,
        cooldown_seconds: float = 300.0,
    ) -> None:
        warn_map = self.__dict__.setdefault("_summary_guard_warn_at", {})
        now = time.monotonic()
        last = warn_map.get(key)
        if isinstance(last, (int, float)) and (now - float(last)) < max(1.0, float(cooldown_seconds)):
            return
        warn_map[key] = now
        if len(warn_map) > 256:
            oldest_key = min(warn_map, key=lambda item: float(warn_map.get(item) or 0.0))
            warn_map.pop(oldest_key, None)
        logger.warning(message, *args)

    def _summary_today_usage_stats(self, *, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        day = datetime.now(local_tz()).strftime("%Y-%m-%d")
        store = (
            payload
            if isinstance(payload, dict)
            else self.__dict__.get("_token_usage")
        )
        if not isinstance(store, dict):
            store = {}
        by_day_task = store.get("by_day_task") if isinstance(store.get("by_day_task"), dict) else {}
        today_tasks = by_day_task.get(day) if isinstance(by_day_task.get(day), dict) else {}
        calls = 0
        errors = 0
        total_tokens = 0
        reported_tokens = 0
        estimated_tokens = 0
        for task_name in self._SUMMARY_USAGE_TASKS:
            bucket = today_tasks.get(task_name)
            if not isinstance(bucket, dict):
                continue
            calls += max(0, self._safe_int(bucket.get("calls")))
            errors += max(0, self._safe_int(bucket.get("errors")))
            total_tokens += max(0, self._safe_int(bucket.get("total_tokens")))
            reported_tokens += max(0, self._safe_int(bucket.get("reported_tokens")))
            estimated_tokens += max(0, self._safe_int(bucket.get("estimated_tokens")))
        error_rate = round(errors / calls, 4) if calls > 0 else 0.0
        return {
            "day": day,
            "calls": calls,
            "errors": errors,
            "error_rate": error_rate,
            "total_tokens": total_tokens,
            "reported_tokens": reported_tokens,
            "estimated_tokens": estimated_tokens,
        }

    def _summary_daily_budget_status(self) -> dict[str, Any]:
        cfg = getattr(self, "config", None)
        daily_max_calls = max(0, cfg.int("memory_summary.daily_max_calls", 0)) if cfg is not None else 0
        daily_max_tokens = max(0, cfg.int("memory_summary.daily_max_tokens", 0)) if cfg is not None else 0
        today = self._summary_today_usage_stats()
        calls_exceeded = daily_max_calls > 0 and today["calls"] >= daily_max_calls
        tokens_exceeded = daily_max_tokens > 0 and today["total_tokens"] >= daily_max_tokens
        exceeded = bool(calls_exceeded or tokens_exceeded)
        if calls_exceeded and tokens_exceeded:
            reason = "daily_calls_and_tokens_exceeded"
        elif calls_exceeded:
            reason = "daily_calls_exceeded"
        elif tokens_exceeded:
            reason = "daily_tokens_exceeded"
        else:
            reason = ""
        return {
            "enabled": bool(daily_max_calls > 0 or daily_max_tokens > 0),
            "exceeded": exceeded,
            "reason": reason,
            "day": today["day"],
            "calls_today": today["calls"],
            "daily_max_calls": daily_max_calls,
            "tokens_today": today["total_tokens"],
            "daily_max_tokens": daily_max_tokens,
        }

    def _summary_high_error_rate_advisory(
        self,
        *,
        payload: dict[str, Any] | None = None,
        circuit_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        source = (
            payload
            if isinstance(payload, dict)
            else self.__dict__.get("_token_usage")
        )
        if not isinstance(source, dict):
            source = {}
        breaker = (
            circuit_snapshot
            if isinstance(circuit_snapshot, dict)
            else self._summary_circuit_breaker_snapshot()
        )
        today = self._summary_today_usage_stats(payload=source)
        scope = "today"
        calls = today["calls"]
        errors = today["errors"]
        day = today["day"]
        if calls == 0 and not (isinstance(source.get("by_day_task"), dict) and source.get("by_day_task")):
            by_task = source.get("by_task") if isinstance(source.get("by_task"), dict) else {}
            for task_name in self._SUMMARY_USAGE_TASKS:
                bucket = by_task.get(task_name)
                if not isinstance(bucket, dict):
                    continue
                calls += max(0, self._safe_int(bucket.get("calls")))
                errors += max(0, self._safe_int(bucket.get("errors")))
            scope = "overall"
        error_rate = round(errors / calls, 4) if calls > 0 else 0.0
        rate_threshold = 0.15
        min_calls = 10
        abs_error_threshold = 20
        rate_high = (calls >= min_calls and error_rate >= rate_threshold) or (errors >= abs_error_threshold)
        circuit_open = bool(breaker.get("open"))
        if not rate_high and not circuit_open:
            return None
        reasons = list(breaker.get("reasons") or [])
        quota_tripped = "quota_billing" in reasons
        if quota_tripped:
            tip = (
                "总结模型触发额度/账单耗尽（HTTP 402 / quota），已自动进入长冷却熔断以停止空耗。"
                "请检查模型余额或更换总结模型，必要时配置 memory_summary.daily_max_calls / daily_max_tokens。"
            )
            code = "summary_quota_circuit_open"
        elif circuit_open and not rate_high:
            tip = (
                f"总结模型因连续瞬时故障处于全局熔断冷却中（剩余约 {int(breaker.get('max_remaining_seconds') or 0)} 秒），"
                "已自动阻断多会话并发重试；冷却结束后将单探针自动恢复。"
            )
            code = "summary_circuit_open"
        else:
            tip = (
                f"记忆总结报错率偏高（{errors}/{calls}，{error_rate * 100:.1f}%），"
                "建议排查总结模型连通性、额度与结构化输出兼容性，并可按需设置 "
                "memory_summary.daily_max_calls / daily_max_tokens 保护预算。"
            )
            code = "high_summary_error_rate"
        return {
            "code": code,
            "scope": scope,
            "day": day,
            "calls": calls,
            "errors": errors,
            "error_rate": error_rate,
            "threshold_rate": rate_threshold,
            "min_calls": min_calls,
            "circuit_open": circuit_open,
            "circuit_reasons": reasons,
            "tip": tip,
        }

    @staticmethod
    def _extract_exception_status_code(exc: BaseException) -> int:
        for attr in ("status_code", "status", "http_status"):
            val = getattr(exc, attr, None)
            if val is not None and not isinstance(val, bool):
                try:
                    return int(val)
                except (TypeError, ValueError):
                    pass
        response = getattr(exc, "response", None)
        if response is not None:
            for attr in ("status_code", "status"):
                val = getattr(response, attr, None)
                if val is not None and not isinstance(val, bool):
                    try:
                        return int(val)
                    except (TypeError, ValueError):
                        pass
        return 0

    @classmethod
    def _extract_structured_error_codes(cls, exc: BaseException) -> set[str]:
        codes: set[str] = set()
        for attr in ("code", "type", "error_type", "error_code"):
            raw = getattr(exc, attr, None)
            if isinstance(raw, str) and raw.strip():
                codes.add(raw.strip().lower())
        for container_attr in ("body", "error", "details"):
            container = getattr(exc, container_attr, None)
            if isinstance(container, dict):
                for key in ("code", "type", "error_code", "error_type"):
                    raw = container.get(key)
                    if isinstance(raw, str) and raw.strip():
                        codes.add(raw.strip().lower())
                nested = container.get("error")
                if isinstance(nested, dict):
                    for key in ("code", "type", "error_code", "error_type"):
                        raw = nested.get(key)
                        if isinstance(raw, str) and raw.strip():
                            codes.add(raw.strip().lower())
        return codes

    @classmethod
    def _summary_failure_is_quota_or_billing(cls, error: Any) -> bool:
        text = clean_text(error, 1000).lower()
        if not text or text.startswith("repair:"):
            return False
        if any(marker in text for marker in cls._SUMMARY_QUOTA_BILLING_ASCII_MARKERS):
            return True
        return bool(cls._SUMMARY_HTTP_402_RE.search(text))

    @classmethod
    def _summary_exception_is_quota_or_billing(
        cls, exc: BaseException, error_text: str = ""
    ) -> bool:
        if isinstance(exc, SummaryFormatError):
            return False
        code = cls._extract_exception_status_code(exc)
        if code == 402:
            return True
        if cls._extract_structured_error_codes(exc) & cls._SUMMARY_QUOTA_BILLING_CODES:
            return True
        return cls._summary_failure_is_quota_or_billing(
            error_text or f"{type(exc).__name__}: {exc}"
        )

    @classmethod
    def _summary_failure_is_transient(cls, error: Any) -> bool:
        text = clean_text(error, 1000).lower()
        if not text or text.startswith("repair:"):
            return False
        if cls._summary_failure_is_quota_or_billing(text):
            return False
        markers = (
            "connection error",
            "connectionerror",
            "apiconnectionerror",
            "apitimeouterror",
            "timeoutexception",
            "connecterror",
            "connecttimeout",
            "connection reset",
            "connection refused",
            "connection aborted",
            "connection closed",
            "broken pipe",
            "remote end closed",
            "server disconnected",
            "remoteprotocolerror",
            "readerror",
            "readtimeout",
            "network error",
            "servererror",
            "internal server error",
            "internal_server_error",
            "bad gateway",
            "gateway timeout",
            "temporarily unavailable",
            "service unavailable",
            "service_unavailable",
            "overloaded",
            "timeout",
            "timed out",
            "rate limit",
            "rate_limit",
            "ratelimit",
            "too many requests",
            "resource exhausted",
            "queue full",
            "当前无可用凭证",
            "无可用凭证",
            "无可用渠道",
            "连接错误",
            "连接失败",
            "连接超时",
            "连接中断",
            "网络错误",
            "网络异常",
            "网络中断",
            "暂时不可用",
            "服务繁忙",
            "服务过载",
            "队列已满",
        )
        if any(marker in text for marker in markers):
            return True
        if re.search(r"(?:^|\D)(?:429|502|503|504)(?:\D|$)", text):
            return True
        return bool(
            re.search(
                r"(?:server\s*error|internal\s+server\s+error|http(?:/\d(?:\.\d)?)?\s+500"
                r"|status(?:_code)?\s*[=:]\s*500|error\s*code\s*[=:]\s*500"
                r"|\b500\s+(?:internal|server|upstream|error|service|当前无可用))",
                text,
            )
        )

    @classmethod
    def _summary_exception_is_transient(cls, exc: BaseException, error_text: str = "") -> bool:
        if isinstance(exc, SummaryFormatError):
            return False
        if cls._summary_exception_is_quota_or_billing(exc, error_text):
            return False
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
            return True
        code = cls._extract_exception_status_code(exc)
        if code in {429, 500, 502, 503, 504}:
            return True
        if code in {400, 401, 402, 403, 404, 422}:
            return False
        return cls._summary_failure_is_transient(error_text or f"{type(exc).__name__}: {exc}")
