"""Thread-safe per-provider circuit breakers for rerank/embedding and summary LLM calls."""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any

from .models import clean_text, utc_now
from .sensitive_data import redact_sensitive_text


@dataclass(slots=True)
class _BreakerState:
    consecutive_failures: int = 0
    open_until: float = 0.0
    half_open_in_flight: bool = False
    trip_count: int = 0
    last_reason: str = ""
    last_error: str = ""
    opened_at_wall: str = ""


class RerankCircuitBreaker:
    """Thread-safe per-provider circuit breaker for failing/timing-out rerank/embedding providers.

    Tracks consecutive transport/timeout/provider exceptions across per-turn
    ``RetrievalEngine`` instances. Once ``failure_threshold`` consecutive failures
    occur, subsequent requests skip the provider call for ``cooldown_seconds``
    (optionally backing off exponentially up to ``max_cooldown_seconds`` on
    consecutive trips/failed probes), then allow a single half-open probe.
    """

    @staticmethod
    def _normalize_threshold(value: Any) -> int:
        if isinstance(value, bool):
            return 0
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError, OverflowError):
            return 0

    @staticmethod
    def _normalize_cooldown(value: Any) -> float:
        if isinstance(value, bool):
            return 0.0
        try:
            cooldown = float(value or 0.0)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(cooldown) or cooldown <= 0.0:
            return 0.0
        return cooldown

    def __init__(
        self,
        *,
        failure_threshold: int = 2,
        cooldown_seconds: float = 60.0,
        max_cooldown_seconds: float | None = None,
        backoff_factor: float = 2.0,
    ) -> None:
        self._lock = threading.Lock()
        self.failure_threshold = self._normalize_threshold(failure_threshold)
        self.cooldown_seconds = self._normalize_cooldown(cooldown_seconds)
        norm_max = (
            self._normalize_cooldown(max_cooldown_seconds)
            if max_cooldown_seconds is not None
            else self.cooldown_seconds
        )
        self.max_cooldown_seconds = max(self.cooldown_seconds, norm_max) if self.cooldown_seconds > 0.0 else 0.0
        try:
            factor = float(backoff_factor)
        except (TypeError, ValueError, OverflowError):
            factor = 2.0
        self.backoff_factor = factor if math.isfinite(factor) and factor >= 1.0 else 2.0
        self._states: dict[str, _BreakerState] = {}

    def configure(
        self,
        *,
        failure_threshold: int,
        cooldown_seconds: float,
        max_cooldown_seconds: float | None = None,
    ) -> None:
        """Update breaker thresholds dynamically without dropping active state."""
        with self._lock:
            self.failure_threshold = self._normalize_threshold(failure_threshold)
            self.cooldown_seconds = self._normalize_cooldown(cooldown_seconds)
            norm_max = (
                self._normalize_cooldown(max_cooldown_seconds)
                if max_cooldown_seconds is not None
                else self.cooldown_seconds
            )
            self.max_cooldown_seconds = max(self.cooldown_seconds, norm_max) if self.cooldown_seconds > 0.0 else 0.0
            if self.failure_threshold <= 0 or self.cooldown_seconds <= 0.0:
                self._states.clear()

    def is_open(self, provider_id: str, *, now: float | None = None) -> bool:
        """Return True when ``provider_id`` is currently inside an open cooldown window."""
        key = clean_text(provider_id, 160) or "<auto>"
        current = time.monotonic() if now is None else float(now)
        with self._lock:
            if self.failure_threshold <= 0 or self.cooldown_seconds <= 0.0:
                return False
            state = self._states.get(key)
            if state is None or state.open_until <= 0.0:
                return False
            return current < state.open_until

    def allow_request(self, provider_id: str, *, now: float | None = None) -> tuple[bool, bool]:
        """Return ``(allowed, is_half_open_probe)`` for ``provider_id``."""
        key = clean_text(provider_id, 160) or "<auto>"
        current = time.monotonic() if now is None else float(now)
        with self._lock:
            if self.failure_threshold <= 0 or self.cooldown_seconds <= 0.0:
                return True, False
            state = self._states.get(key)
            if state is None or state.open_until <= 0.0:
                return True, False
            if current < state.open_until:
                return False, False
            if state.half_open_in_flight:
                return False, False
            state.half_open_in_flight = True
            return True, True

    def record_success(self, provider_id: str) -> None:
        """Reset failure count and close the circuit after a successful response."""
        key = clean_text(provider_id, 160) or "<auto>"
        with self._lock:
            self._states.pop(key, None)

    def record_failure(
        self,
        provider_id: str,
        *,
        is_probe: bool = False,
        now: float | None = None,
    ) -> None:
        """Record a transport/timeout/provider exception and trip cooldown when needed."""
        key = clean_text(provider_id, 160) or "<auto>"
        current = time.monotonic() if now is None else float(now)
        with self._lock:
            if self.failure_threshold <= 0 or self.cooldown_seconds <= 0.0:
                self._states.pop(key, None)
                return
            state = self._states.get(key)
            if state is None:
                state = _BreakerState()
                self._states[key] = state
            state.half_open_in_flight = False
            state.consecutive_failures += 1
            if is_probe or state.consecutive_failures >= self.failure_threshold:
                state.trip_count += 1
                scaled = self.cooldown_seconds * (self.backoff_factor ** max(0, state.trip_count - 1))
                effective_cooldown = (
                    min(self.max_cooldown_seconds, scaled)
                    if self.max_cooldown_seconds > 0.0
                    else self.cooldown_seconds
                )
                state.open_until = current + effective_cooldown

    def release_probe(self, provider_id: str) -> None:
        """Release an aborted half-open probe without counting cancellation as a failure."""
        key = clean_text(provider_id, 160) or "<auto>"
        with self._lock:
            state = self._states.get(key)
            if state is not None:
                state.half_open_in_flight = False


ProviderCircuitBreaker = RerankCircuitBreaker


class SummaryProviderCircuitBreaker(RerankCircuitBreaker):
    """Per-provider cross-session circuit breaker for summary LLM calls.

    - Normal transient failures (5xx/429/timeout) trip at ``failure_threshold``
      (default 5) with exponential cooldown ``300s -> 900s -> 1800s`` and a
      single half-open probe once cooldown elapses.
    - Quota / billing exhaustion (HTTP 402 or structured quota error codes)
      trips an immediate dedicated cooldown (>= 3600s) even on the first hit.
    """

    DEFAULT_FAILURE_THRESHOLD = 5
    DEFAULT_COOLDOWN_SECONDS = 300.0
    DEFAULT_MAX_COOLDOWN_SECONDS = 1800.0
    DEFAULT_BACKOFF_FACTOR = 3.0
    DEFAULT_QUOTA_COOLDOWN_SECONDS = 3600.0

    def __init__(
        self,
        *,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        max_cooldown_seconds: float = DEFAULT_MAX_COOLDOWN_SECONDS,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    ) -> None:
        super().__init__(
            failure_threshold=failure_threshold,
            cooldown_seconds=cooldown_seconds,
            max_cooldown_seconds=max_cooldown_seconds,
            backoff_factor=backoff_factor,
        )

    def configure(
        self,
        *,
        failure_threshold: int,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        max_cooldown_seconds: float | None = DEFAULT_MAX_COOLDOWN_SECONDS,
    ) -> None:
        """Update transient breaker thresholds while preserving active billing trips."""
        with self._lock:
            self.failure_threshold = self._normalize_threshold(failure_threshold)
            self.cooldown_seconds = self._normalize_cooldown(cooldown_seconds)
            norm_max = (
                self._normalize_cooldown(max_cooldown_seconds)
                if max_cooldown_seconds is not None
                else self.cooldown_seconds
            )
            self.max_cooldown_seconds = (
                max(self.cooldown_seconds, norm_max) if self.cooldown_seconds > 0.0 else 0.0
            )
            if self.failure_threshold <= 0 or self.cooldown_seconds <= 0.0:
                for key in list(self._states):
                    if self._states[key].last_reason != "quota_billing":
                        self._states.pop(key, None)

    def is_open(self, provider_id: str, *, now: float | None = None) -> bool:
        key = clean_text(provider_id, 160) or "<auto>"
        current = time.monotonic() if now is None else float(now)
        with self._lock:
            state = self._states.get(key)
            if state is None or state.open_until <= 0.0:
                return False
            if (
                state.last_reason != "quota_billing"
                and (self.failure_threshold <= 0 or self.cooldown_seconds <= 0.0)
            ):
                return False
            return current < state.open_until

    def allow_request(self, provider_id: str, *, now: float | None = None) -> tuple[bool, bool]:
        key = clean_text(provider_id, 160) or "<auto>"
        current = time.monotonic() if now is None else float(now)
        with self._lock:
            state = self._states.get(key)
            if state is None or state.open_until <= 0.0:
                return True, False
            if (
                state.last_reason != "quota_billing"
                and (self.failure_threshold <= 0 or self.cooldown_seconds <= 0.0)
            ):
                return True, False
            if current < state.open_until:
                return False, False
            if state.half_open_in_flight:
                return False, False
            state.half_open_in_flight = True
            return True, True

    def remaining_seconds(self, provider_id: str, *, now: float | None = None) -> float:
        key = clean_text(provider_id, 160) or "<auto>"
        current = time.monotonic() if now is None else float(now)
        with self._lock:
            state = self._states.get(key)
            if state is None or state.open_until <= current:
                return 0.0
            return max(0.0, state.open_until - current)

    def record_transient_failure(
        self,
        provider_id: str,
        *,
        is_probe: bool = False,
        error: str = "",
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record a transient failure and return the resulting breaker status."""
        key = clean_text(provider_id, 160) or "<auto>"
        current = time.monotonic() if now is None else float(now)
        safe_error = clean_text(redact_sensitive_text(str(error or "")), 240)
        with self._lock:
            if self.failure_threshold <= 0 or self.cooldown_seconds <= 0.0:
                existing = self._states.get(key)
                if existing is not None and existing.last_reason != "quota_billing":
                    self._states.pop(key, None)
                return {
                    "provider_id": key,
                    "opened": False,
                    "newly_opened": False,
                    "remaining_seconds": 0,
                    "consecutive_failures": 0,
                    "trip_count": 0,
                    "reason": "transient",
                }
            state = self._states.get(key)
            if state is None:
                state = _BreakerState()
                self._states[key] = state
            was_open = state.open_until > current
            state.half_open_in_flight = False
            state.consecutive_failures += 1
            state.last_reason = "transient"
            if safe_error:
                state.last_error = safe_error
            opened = False
            if is_probe or state.consecutive_failures >= self.failure_threshold:
                state.trip_count += 1
                scaled = self.cooldown_seconds * (self.backoff_factor ** max(0, state.trip_count - 1))
                effective_cooldown = (
                    min(self.max_cooldown_seconds, scaled)
                    if self.max_cooldown_seconds > 0.0
                    else self.cooldown_seconds
                )
                state.open_until = current + effective_cooldown
                state.opened_at_wall = utc_now()
                opened = True
            remaining = max(0, int(math.ceil(state.open_until - current))) if state.open_until > current else 0
            return {
                "provider_id": key,
                "opened": opened or state.open_until > current,
                "newly_opened": opened and not was_open,
                "remaining_seconds": remaining,
                "consecutive_failures": state.consecutive_failures,
                "trip_count": state.trip_count,
                "reason": state.last_reason,
            }

    def trip_immediate(
        self,
        provider_id: str,
        *,
        cooldown_seconds: float = DEFAULT_QUOTA_COOLDOWN_SECONDS,
        reason: str = "quota_billing",
        error: str = "",
        now: float | None = None,
    ) -> dict[str, Any]:
        """Immediately open a provider circuit for a dedicated long cooldown."""
        key = clean_text(provider_id, 160) or "<auto>"
        current = time.monotonic() if now is None else float(now)
        effective_cooldown = max(
            self.DEFAULT_QUOTA_COOLDOWN_SECONDS,
            self._normalize_cooldown(cooldown_seconds),
        )
        safe_reason = clean_text(reason, 60) or "quota_billing"
        safe_error = clean_text(redact_sensitive_text(str(error or "")), 240)
        with self._lock:
            state = self._states.get(key)
            if state is None:
                state = _BreakerState()
                self._states[key] = state
            was_open = state.open_until > current
            state.half_open_in_flight = False
            state.consecutive_failures += 1
            state.trip_count += 1
            state.last_reason = safe_reason
            if safe_error:
                state.last_error = safe_error
            state.open_until = max(state.open_until, current + effective_cooldown)
            state.opened_at_wall = utc_now()
            remaining = max(0, int(math.ceil(state.open_until - current)))
            return {
                "provider_id": key,
                "opened": True,
                "newly_opened": not was_open,
                "remaining_seconds": remaining,
                "consecutive_failures": state.consecutive_failures,
                "trip_count": state.trip_count,
                "reason": state.last_reason,
            }

    def status_snapshot(self, *, now: float | None = None) -> dict[str, Any]:
        """Return a read-only diagnostic snapshot of all tracked summary providers."""
        current = time.monotonic() if now is None else float(now)
        providers: dict[str, dict[str, Any]] = {}
        open_count = 0
        half_open_count = 0
        max_remaining = 0
        reasons: set[str] = set()
        with self._lock:
            for key, state in self._states.items():
                if (
                    state.last_reason != "quota_billing"
                    and (self.failure_threshold <= 0 or self.cooldown_seconds <= 0.0)
                ):
                    continue
                if state.open_until > current:
                    prov_state = "circuit_open"
                    remaining = max(1, int(math.ceil(state.open_until - current)))
                    open_count += 1
                    max_remaining = max(max_remaining, remaining)
                    if state.last_reason:
                        reasons.add(state.last_reason)
                elif state.open_until > 0.0:
                    prov_state = "half_open"
                    remaining = 0
                    half_open_count += 1
                    if state.last_reason:
                        reasons.add(state.last_reason)
                else:
                    prov_state = "closed"
                    remaining = 0
                if prov_state != "closed" or state.consecutive_failures > 0:
                    providers[key] = {
                        "state": prov_state,
                        "reason": state.last_reason or "transient",
                        "remaining_seconds": remaining,
                        "consecutive_failures": int(state.consecutive_failures),
                        "trip_count": int(state.trip_count),
                        "half_open_in_flight": bool(state.half_open_in_flight),
                        "opened_at": state.opened_at_wall,
                        "last_error": state.last_error,
                    }
            threshold = self.failure_threshold
            cooldown = self.cooldown_seconds
            max_cooldown = self.max_cooldown_seconds
        overall_state = (
            "circuit_open"
            if open_count > 0
            else "half_open"
            if half_open_count > 0
            else "closed"
        )
        return {
            "state": overall_state,
            "open": open_count > 0,
            "open_count": open_count,
            "half_open_count": half_open_count,
            "max_remaining_seconds": max_remaining,
            "reasons": sorted(reasons),
            "failure_threshold": threshold,
            "cooldown_seconds": cooldown,
            "max_cooldown_seconds": max_cooldown,
            "providers": providers,
        }
