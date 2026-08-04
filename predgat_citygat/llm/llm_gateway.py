"""Groq OpenAI-compatible async LLM gateway with multi-key rate-limit rotation."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import aiohttp
import yaml

from .output_parser import parse_llm_decision

LOGGER = logging.getLogger(__name__)

_PLACEHOLDER = "REPLACE_ME"


def load_groq_api_keys(secrets_path: str = "configs/secrets.yaml") -> list[str]:
    """Load Groq API keys from environment and/or secrets file.

    Supports both the new list format (``groq_api_keys``) and the legacy
    single-key format (``groq_api_key``).  The ``GROQ_API_KEY`` environment
    variable is always prepended if it contains a real key.

    Returns:
        Ordered list of valid API key strings (at least one).

    Raises:
        RuntimeError: If no valid key is found.
    """
    keys: list[str] = []

    # 1. Environment variable (highest priority)
    env_key = os.environ.get("GROQ_API_KEY", "")
    if env_key and _PLACEHOLDER not in env_key:
        keys.append(env_key)

    # 2. Secrets file
    try:
        with open(secrets_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        # New list format
        raw_list = data.get("groq_api_keys", [])
        if isinstance(raw_list, list):
            for k in raw_list:
                k = str(k).strip()
                if k and _PLACEHOLDER not in k and k not in keys:
                    keys.append(k)

        # Legacy single-key format (backward compat)
        legacy = str(data.get("groq_api_key", "")).strip()
        if legacy and _PLACEHOLDER not in legacy and legacy not in keys:
            keys.append(legacy)

    except FileNotFoundError:
        pass

    if not keys:
        raise RuntimeError(
            "No Groq API key found. Either:\n"
            "  1. Set environment variable: export GROQ_API_KEY=your_key\n"
            "  2. Edit configs/secrets.yaml and fill in groq_api_keys list"
        )
    return keys


# Backward-compatible alias — returns the first valid key as a string.
def load_groq_api_key(secrets_path: str = "configs/secrets.yaml") -> str:
    """Return the first available Groq API key (backward-compat wrapper)."""
    return load_groq_api_keys(secrets_path)[0]


@dataclass
class LLMDecision:
    """Parsed LLM intervention decision."""

    decision: str
    final_phase: int
    trajectory_verdict: str
    dominant_scenario: str
    prediction_confidence: str
    trajectory_reason: str
    scenario_reason: str
    temporal_note: str | None
    backend_id: str
    latency_ms: float
    fallback_used: bool
    fallback_reason: str | None


class LLMGateway:
    """Async Groq client with automatic key rotation on rate-limit errors.

    When a request with key *k* fails with HTTP 429 (rate limit), the gateway
    immediately retries with the next key in the rotation.  A full rotation
    without success degrades gracefully to the RL fallback action.

    Args:
        config_path: Backend YAML path.
        secrets_path: Secrets YAML path.
    """

    def __init__(
        self,
        config_path: str = "configs/llm_backends.yaml",
        secrets_path: str = "configs/secrets.yaml",
    ) -> None:
        self.config_path = Path(config_path)
        self.secrets_path = secrets_path
        with open(self.config_path, encoding="utf-8") as f:
            self.config = yaml.safe_load(f) or {}
        api = self.config.get("api", {})
        self.base_url = str(api.get("base_url", "https://api.groq.com/openai/v1")).rstrip("/")

        # Load all available keys at construction time; refresh lazily on 401.
        self._keys: list[str] = load_groq_api_keys(secrets_path)
        # Round-robin index tracked per-gateway instance so concurrent calls
        # across intersections don't always hammer the same key.
        self._key_index: int = 0
        self._semaphore: asyncio.Semaphore | None = None

        # Rate-limiting per key: space out requests to satisfy RPM limits (e.g. 30 RPM = 2.0s interval)
        self._rate_limit_interval: float = float(api.get("rate_limit_interval_sec", 2.0))
        n_keys = len(self._keys)
        self._last_use_time: list[float] = [0.0] * n_keys
        self._key_locks: list[asyncio.Lock] = [asyncio.Lock() for _ in range(n_keys)]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def decide(
        self,
        backend_id: str,
        prompt: str,
        legal_phases: list[int],
        rl_proposed_phase: int,
    ) -> LLMDecision:
        """Call a backend and return a validated decision.

        Rotates through all available API keys on HTTP 429 (rate limit).

        Args:
            backend_id: Backend key from config.
            prompt: Full prompt string.
            legal_phases: Legal signal phases.
            rl_proposed_phase: Fallback RL phase.

        Returns:
            Decision dataclass.
        """
        started = time.perf_counter()
        backends: Mapping[str, Any] = self.config.get("backends", {})
        backend = dict(backends.get(backend_id, {}))
        if not backend or not backend.get("enabled", False):
            return self._fallback(backend_id, rl_proposed_phase, started, "backend_disabled")

        timeout_ms = int(backend.get("timeout_ms", 500))
        payload = {
            "model": backend["model_id"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(backend.get("temperature", 0.0)),
            "max_tokens": int(backend.get("max_tokens", 512)),
        }

        # Initialize semaphore lazily on the first call
        if self._semaphore is None:
            api = self.config.get("api", {})
            limit = int(api.get("concurrency_limit", 3))
            self._semaphore = asyncio.Semaphore(limit)

        # Per-backend rate limit interval overrides the global default.
        # Heavy models (e.g. qwen3_32b) have much lower Groq RPM limits.
        rate_interval = float(
            backend.get("rate_limit_interval_sec", self._rate_limit_interval)
        )

        n_keys = len(self._keys)
        # Pre-allocate starting key index for this request to avoid collision in concurrent calls
        start_key_index = self._key_index
        self._key_index = (self._key_index + 1) % n_keys

        async with self._semaphore:
            last_reason = "rate_limit_all_keys"
            for pass_idx in range(2):
                for attempt in range(n_keys):
                    key_idx = (start_key_index + attempt) % n_keys
                    api_key = self._keys[key_idx]
                    
                    # Space out requests per key to satisfy RPM rate limits
                    async with self._key_locks[key_idx]:
                        now = time.perf_counter()
                        earliest_time = self._last_use_time[key_idx] + rate_interval
                        target_time = max(earliest_time, now)
                        self._last_use_time[key_idx] = target_time
                    
                    sleep_time = target_time - now
                    if sleep_time > 0:
                        await asyncio.sleep(sleep_time)


                    try:
                        result = await self._post(api_key, payload, timeout_ms, started)
                        if result is not None:
                            # Advance the shared index so the next call starts from the
                            # *next* key (round-robin load distribution).
                            self._key_index = (key_idx + 1) % n_keys
                            raw, latency_ms = result
                            parsed, fallback_reason = parse_llm_decision(raw, legal_phases, rl_proposed_phase)
                            return LLMDecision(
                                decision=str(parsed["decision"]),
                                final_phase=int(parsed["final_phase"]),
                                trajectory_verdict=str(parsed["trajectory_verdict"]),
                                dominant_scenario=str(parsed["dominant_scenario"]),
                                prediction_confidence=str(parsed["prediction_confidence"]),
                                trajectory_reason=str(parsed.get("trajectory_reason", "")),
                                scenario_reason=str(parsed.get("scenario_reason", "")),
                                temporal_note=parsed.get("temporal_note"),
                                backend_id=backend_id,
                                latency_ms=latency_ms,
                                fallback_used=fallback_reason is not None,
                                fallback_reason=fallback_reason,
                            )
                        # result is None → rate-limited on this key; sleep slightly and try the next
                        LOGGER.warning(
                            "Groq key #%d rate-limited (attempt %d/%d) for backend %s; rotating.",
                            key_idx,
                            attempt + 1,
                            n_keys,
                            backend_id,
                        )
                        last_reason = "rate_limit_all_keys"
                        await asyncio.sleep(0.2 + random.uniform(0.05, 0.15))  # brief pause with jitter to spread out requests
                    except (asyncio.TimeoutError, aiohttp.ClientError) as exc:
                        LOGGER.warning(
                            "Groq key #%d timed out or failed (attempt %d/%d) for %s: %s; rotating.",
                            key_idx,
                            attempt + 1,
                            n_keys,
                            backend_id,
                            exc,
                        )
                        last_reason = "timeout_or_client_error"
                        await asyncio.sleep(0.1 + random.uniform(0.05, 0.15))  # brief pause with jitter
                    except (KeyError, RuntimeError) as exc:
                        LOGGER.warning(
                            "Groq key #%d validation error (attempt %d/%d) for %s: %s; rotating.",
                            key_idx,
                            attempt + 1,
                            n_keys,
                            backend_id,
                            exc,
                        )
                        last_reason = "validation_error"

                if pass_idx == 0:
                    LOGGER.warning("All %d Groq keys rate-limited/failed in first pass. Sleeping 1s before retry pass...", n_keys)
                    await asyncio.sleep(1.0 + random.uniform(0.1, 0.3))

            # All keys exhausted or failed
            LOGGER.warning("All %d Groq keys exhausted/failed for backend %s after 2 passes; using RL fallback.", n_keys, backend_id)
            return self._fallback(backend_id, rl_proposed_phase, started, last_reason)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _post(
        self,
        api_key: str,
        payload: dict[str, Any],
        timeout_ms: int,
        started: float,
    ) -> tuple[str, float] | None:
        """POST to Groq and return (raw_text, latency_ms), or None on 429.

        Returns:
            ``(raw_response, latency_ms)`` on success, ``None`` on 429.

        Raises:
            asyncio.TimeoutError: If the request times out.
            aiohttp.ClientError: On any HTTP client error other than 429.
            KeyError: If the response JSON is missing expected fields.
        """
        timeout = aiohttp.ClientTimeout(total=timeout_ms / 1000.0)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept-Encoding": "gzip, deflate",
        }
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            ) as response:
                latency_ms = (time.perf_counter() - started) * 1000.0
                if response.status == 429:
                    return None  # Signal: rotate to next key
                response.raise_for_status()
                data = await response.json()
        raw = data["choices"][0]["message"]["content"]
        return raw, latency_ms

    @staticmethod
    def _fallback(
        backend_id: str,
        rl_proposed_phase: int,
        started: float,
        fallback_reason: str,
    ) -> LLMDecision:
        latency_ms = (time.perf_counter() - started) * 1000.0
        return LLMDecision(
            decision="accept",
            final_phase=int(rl_proposed_phase),
            trajectory_verdict="similar",
            dominant_scenario="normal",
            prediction_confidence="low",
            trajectory_reason="Fallback to RL action.",
            scenario_reason="LLM request failed or output was invalid.",
            temporal_note=None,
            backend_id=backend_id,
            latency_ms=latency_ms,
            fallback_used=True,
            fallback_reason=fallback_reason,
        )
