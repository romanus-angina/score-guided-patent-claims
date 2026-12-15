"""The only module that calls a model provider.

Every pipeline and judge call goes through ``call_llm``. Local stages use ``timed``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv

from patentagent.config import project_root
from filelock import FileLock

from patentagent.storage import append_jsonl, ensure_dir
from patentagent.tokens import count_messages, count_tokens

logger = logging.getLogger("patentagent.llm")

_TRACKERS: dict[str, "BudgetTracker"] = {}
_TRACKERS_LOCK = threading.Lock()
_SEEN_PROMPTS: dict[str, set[str]] = {}
_SEEN_LOCK = threading.Lock()

_KEY_NAMES = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


class BudgetExceeded(RuntimeError):
    def __init__(self, provider: str, spent: float, reserved: float, estimate: float, cap: float):
        self.provider = provider
        self.spent = spent
        self.reserved = reserved
        self.estimate = estimate
        self.cap = cap
        super().__init__(
            f"Budget exceeded for {provider}: spent ${spent:.4f} + reserved ${reserved:.4f} "
            f"+ estimated ${estimate:.4f} exceeds cap ${cap:.4f}. No request was sent."
        )


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cache_hit: bool
    would_have_cached: bool
    latency_s: float
    retries: int
    rate_limit_wait_s: float
    temperature_applied: bool
    parsed: Any = None
    error: str | None = None


@dataclass
class RunContext:
    run_id: str
    config: dict[str, Any]
    patent_id: str | None = None
    condition: str | None = None
    iteration: int | None = None
    root: Path | None = None
    stats: dict[str, float] = field(default_factory=lambda: {"n_429": 0.0, "rate_limit_wait_s": 0.0})
    stats_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def resolved_root(self) -> Path:
        return self.root or project_root()

    def runs_dir(self) -> Path:
        return self.resolved_root() / "runs"

    def run_dir(self) -> Path:
        return self.runs_dir() / self.run_id

    def cache_dir(self) -> Path:
        return self.runs_dir() / "cache"

    def child(self, **kwargs: Any) -> "RunContext":
        return RunContext(
            run_id=kwargs.get("run_id", self.run_id),
            config=self.config,
            patent_id=kwargs.get("patent_id", self.patent_id),
            condition=kwargs.get("condition", self.condition),
            iteration=kwargs.get("iteration", self.iteration),
            root=self.resolved_root(),
            stats=self.stats,
            stats_lock=self.stats_lock,
        )

    def add_stat(self, key: str, value: float) -> None:
        with self.stats_lock:
            self.stats[key] = float(self.stats.get(key, 0.0)) + float(value)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def provider_of(model: str) -> str:
    if "/" in model:
        return model.split("/", 1)[0]
    lowered = model.lower()
    if lowered.startswith("claude"):
        return "anthropic"
    return "openai"


def bare_model_name(model: str) -> str:
    return model.split("/", 1)[1] if "/" in model else model


def cost_usd(model: str, input_tokens: int, output_tokens: int, prices: dict[str, Any]) -> float:
    if model not in prices:
        raise KeyError(f"No price row for {model}. Add it under prices in config.yaml.")
    row = prices[model]
    return (
        input_tokens * float(row["input_per_1m"]) + output_tokens * float(row["output_per_1m"])
    ) / 1_000_000.0


def _sum_spent(runs_dir: Path) -> dict[str, float]:
    spent: dict[str, float] = {}
    if not runs_dir.exists():
        return spent
    for path in runs_dir.glob("*/calls.jsonl"):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("cache_hit") or rec.get("error"):
                continue
            model = rec.get("model") or ""
            if not model:
                continue
            provider = provider_of(model)
            spent[provider] = spent.get(provider, 0.0) + float(rec.get("cost_usd") or 0.0)
    return spent


class BudgetTracker:
    """In-process reservation plus a startup total rebuilt from calls.jsonl."""

    def __init__(self, root: Path, caps: dict[str, Any]):
        self.root = root
        self.caps = {key: float(value) for key, value in caps.items()}
        self.spent = _sum_spent(root / "runs")
        self.reserved: dict[str, float] = {key: 0.0 for key in self.caps}
        self._lock = threading.Lock()

    def reserve(self, provider: str, estimate: float) -> None:
        if provider not in self.caps:
            raise KeyError(f"No budget cap for provider {provider}")
        with self._lock:
            spent = self.spent.get(provider, 0.0)
            reserved = self.reserved.get(provider, 0.0)
            cap = self.caps[provider]
            if spent + reserved + estimate > cap + 1e-12:
                raise BudgetExceeded(provider, spent, reserved, estimate, cap)
            self.reserved[provider] = reserved + estimate

    def settle(self, provider: str, estimate: float, actual: float) -> None:
        with self._lock:
            self.reserved[provider] = max(0.0, self.reserved.get(provider, 0.0) - estimate)
            self.spent[provider] = self.spent.get(provider, 0.0) + actual

    def release(self, provider: str, estimate: float) -> None:
        self.settle(provider, estimate, 0.0)


def get_budget_tracker(root: Path, caps: dict[str, Any]) -> BudgetTracker:
    key = str(root.resolve())
    with _TRACKERS_LOCK:
        tracker = _TRACKERS.get(key)
        if tracker is None:
            tracker = BudgetTracker(root, caps)
            _TRACKERS[key] = tracker
        return tracker


def reset_budget_trackers() -> None:
    with _TRACKERS_LOCK:
        _TRACKERS.clear()
    with _SEEN_LOCK:
        _SEEN_PROMPTS.clear()


def _load_env(root: Path) -> None:
    load_dotenv(root / ".env")


def _require_key(provider: str) -> None:
    name = _KEY_NAMES.get(provider)
    if name and not os.environ.get(name):
        raise RuntimeError(f"Missing {name} in the environment or .env. No request was sent.")


def _content_key(model: str, messages: list[dict], temperature: float | None, response_format: Any) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "response_format": response_format,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _resume_key(run_ctx: RunContext, stage: str, attempt: int) -> str:
    payload = {
        "run_id": run_ctx.run_id,
        "patent_id": run_ctx.patent_id,
        "condition": run_ctx.condition,
        "iteration": run_ctx.iteration,
        "stage": stage,
        "attempt": attempt,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _content_path(run_ctx: RunContext, key: str) -> Path:
    return run_ctx.cache_dir() / f"{key}.json"


def _resume_path(run_ctx: RunContext, key: str) -> Path:
    return run_ctx.run_dir() / "resume" / f"{key}.json"


def _load_seen_prompts(run_ctx: RunContext) -> set[str]:
    found: set[str] = set()
    path = run_ctx.run_dir() / "calls.jsonl"
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        digest = record.get("prompt_hash")
        if digest:
            found.add(str(digest))
    return found


def _remember_prompt(run_ctx: RunContext, prompt_hash: str) -> bool:
    """True when this prompt hash was already logged in the same run."""
    key = str(run_ctx.run_dir())
    with _SEEN_LOCK:
        seen = _SEEN_PROMPTS.get(key)
        if seen is None:
            seen = _load_seen_prompts(run_ctx)
            _SEEN_PROMPTS[key] = seen
        repeated = prompt_hash in seen
        seen.add(prompt_hash)
        return repeated


def _read_cache(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_cache(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    temporary.replace(path)


def _status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    if response is not None:
        code = getattr(response, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _is_rate_limit(exc: BaseException) -> bool:
    if _status_code(exc) == 429:
        return True
    name = type(exc).__name__.lower()
    if "ratelimit" in name:
        return True
    message = str(exc).lower()
    return "rate limit" in message or "rate_limit" in message


def _is_server_error(exc: BaseException) -> bool:
    code = _status_code(exc)
    return code is not None and 500 <= code <= 599


def _is_temperature_rejection(exc: BaseException) -> bool:
    message = str(exc).lower()
    if "temperature" not in message:
        return False
    needles = (
        "unsupported",
        "not supported",
        "unexpected",
        "unrecognized",
        "unknown parameter",
        "does not support",
        "not allowed",
        "invalid",
    )
    return any(needle in message for needle in needles)


def _is_response_format_rejection(exc: BaseException) -> bool:
    message = str(exc).lower()
    if "response_format" not in message and "json_object" not in message:
        return False
    needles = ("unsupported", "not supported", "unexpected", "invalid", "unknown", "unrecognized")
    return any(needle in message for needle in needles)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts)
    return "" if content is None else str(content)


def _dig(obj: Any, *keys: str) -> Any:
    current = obj
    for key in keys:
        if current is None:
            return None
        if isinstance(current, dict):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
    return current


@dataclass
class _Completion:
    text: str
    input_tokens: int
    output_tokens: int


def _litellm_recognizes(model: str) -> bool:
    import litellm

    try:
        litellm.get_llm_provider(model)
        return True
    except Exception as exc:
        logger.warning("LiteLLM did not recognize model %s (%s). Falling back to the vendor SDK.", model, exc)
        return False


def _from_litellm(
    model: str,
    messages: list[dict],
    temperature: float | None,
    max_tokens: int,
    response_format: Any,
) -> _Completion:
    import litellm

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if response_format is not None:
        kwargs["response_format"] = response_format
    response = litellm.completion(**kwargs)
    text = ""
    choices = _dig(response, "choices")
    if choices:
        message = _dig(choices[0], "message")
        text = _content_text(_dig(message, "content"))
    usage = _dig(response, "usage")
    input_tokens = int(_dig(usage, "prompt_tokens") or _dig(usage, "input_tokens") or 0)
    output_tokens = int(_dig(usage, "completion_tokens") or _dig(usage, "output_tokens") or 0)
    return _Completion(text=text or "", input_tokens=input_tokens, output_tokens=output_tokens)


def _from_openai_sdk(
    model: str,
    messages: list[dict],
    temperature: float | None,
    max_tokens: int,
    response_format: Any,
) -> _Completion:
    from openai import OpenAI

    client = OpenAI()
    kwargs: dict[str, Any] = {
        "model": bare_model_name(model),
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if response_format is not None:
        kwargs["response_format"] = response_format
    response = client.chat.completions.create(**kwargs)
    text = response.choices[0].message.content or ""
    usage = response.usage
    return _Completion(
        text=text,
        input_tokens=int(usage.prompt_tokens if usage else 0),
        output_tokens=int(usage.completion_tokens if usage else 0),
    )


def _from_anthropic_sdk(
    model: str,
    messages: list[dict],
    temperature: float | None,
    max_tokens: int,
    response_format: Any,
) -> _Completion:
    from anthropic import Anthropic

    system_parts: list[str] = []
    rest: list[dict[str, str]] = []
    for message in messages:
        role = message.get("role", "user")
        text = _content_text(message.get("content"))
        if role == "system":
            system_parts.append(text)
        else:
            rest.append({"role": role, "content": text})
    if response_format is not None:
        system_parts.append("Return only a JSON object.")
    client = Anthropic()
    kwargs: dict[str, Any] = {
        "model": bare_model_name(model),
        "max_tokens": max_tokens,
        "messages": rest or [{"role": "user", "content": ""}],
    }
    if system_parts:
        kwargs["system"] = "\n".join(system_parts)
    if temperature is not None:
        kwargs["temperature"] = temperature
    response = client.messages.create(**kwargs)
    chunks: list[str] = []
    for block in response.content:
        if getattr(block, "type", None) == "text":
            chunks.append(block.text)
    usage = response.usage
    return _Completion(
        text="".join(chunks),
        input_tokens=int(usage.input_tokens if usage else 0),
        output_tokens=int(usage.output_tokens if usage else 0),
    )


def dispatch_completion(
    model: str,
    messages: list[dict],
    temperature: float | None,
    max_tokens: int,
    response_format: Any,
) -> _Completion:
    """Send one request. Tests replace this function."""
    provider = provider_of(model)
    if _litellm_recognizes(model):
        return _from_litellm(model, messages, temperature, max_tokens, response_format)
    logger.warning("Using the %s SDK for unrecognized model %s.", provider, model)
    if provider == "anthropic":
        return _from_anthropic_sdk(model, messages, temperature, max_tokens, response_format)
    if provider == "openai":
        return _from_openai_sdk(model, messages, temperature, max_tokens, response_format)
    raise RuntimeError(f"No SDK fallback for provider {provider}")


def extract_json(text: str) -> Any:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        if raw.endswith("```"):
            raw = raw[: raw.rfind("```")]
        raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start : end + 1])
        start = raw.find("[")
        end = raw.rfind("]")
        if start >= 0 and end > start:
            return json.loads(raw[start : end + 1])
        raise


def _note_temperature(run_ctx: RunContext, model: str) -> None:
    path = run_ctx.run_dir() / "metadata.json"
    ensure_dir(path.parent)
    lock = FileLock(str(path) + ".lock")
    with lock:
        current: dict[str, Any] = {}
        if path.exists():
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                current = {}
        current["temperature_not_applied"] = True
        models = set(current.get("temperature_not_applied_models") or [])
        models.add(model)
        current["temperature_not_applied_models"] = sorted(models)
        path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def _note_judge_sampling(run_ctx: RunContext) -> None:
    path = run_ctx.run_dir() / "metadata.json"
    ensure_dir(path.parent)
    lock = FileLock(str(path) + ".lock")
    with lock:
        current: dict[str, Any] = {}
        if path.exists():
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                current = {}
        current["judge_sampling"] = "default_temperature"
        path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def _log_call(run_ctx: RunContext, record: dict[str, Any], prompt_hash: str) -> bool:
    repeated = _remember_prompt(run_ctx, prompt_hash)
    record["prompt_hash"] = prompt_hash
    record["would_have_cached"] = repeated
    append_jsonl(run_ctx.run_dir() / "calls.jsonl", record)
    return repeated


def _base_record(run_ctx: RunContext, stage: str, model: str) -> dict[str, Any]:
    return {
        "run_id": run_ctx.run_id,
        "patent_id": run_ctx.patent_id,
        "condition": run_ctx.condition,
        "iteration": run_ctx.iteration,
        "stage": stage,
        "model": model,
        "t_start": None,
        "t_end": None,
        "latency_s": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "cache_hit": False,
        "would_have_cached": False,
        "prompt_hash": None,
        "attempt": 0,
        "retries": 0,
        "rate_limit_wait_s": 0.0,
        "error": None,
    }


def _call_with_retries(
    run_ctx: RunContext,
    model: str,
    messages: list[dict],
    temperature: float | None,
    max_tokens: int,
    response_format: Any,
) -> tuple[_Completion, int, float, bool, Any]:
    llm_cfg = run_ctx.config["llm"]
    max_retries = int(llm_cfg["max_retries"])
    base = float(llm_cfg["backoff_base_s"])
    cap = float(llm_cfg["backoff_max_s"])
    jitter = float(llm_cfg["jitter_s"])
    retries = 0
    wait_total = 0.0
    temp_value: float | None = temperature
    temp_applied = temperature is not None
    format_value = response_format
    attempt = 0
    while True:
        try:
            completion = dispatch_completion(model, messages, temp_value, max_tokens, format_value)
            return completion, retries, wait_total, temp_applied, format_value
        except BudgetExceeded:
            raise
        except Exception as exc:
            if temp_value is not None and _is_temperature_rejection(exc):
                logger.warning("Model %s rejected temperature. Retrying once without it.", model)
                _note_temperature(run_ctx, model)
                temp_value = None
                temp_applied = False
                retries += 1
                continue
            if format_value is not None and _is_response_format_rejection(exc):
                logger.warning("Model %s rejected response_format. Retrying once without it.", model)
                format_value = None
                retries += 1
                continue
            retryable = _is_rate_limit(exc) or _is_server_error(exc)
            if not retryable or attempt >= max_retries:
                raise
            delay = min(cap, base * (2 ** attempt))
            if jitter > 0:
                delay += random.uniform(0, jitter)
            if _is_rate_limit(exc):
                wait_total += delay
                run_ctx.add_stat("n_429", 1)
                run_ctx.add_stat("rate_limit_wait_s", delay)
            time.sleep(delay)
            retries += 1
            attempt += 1


def call_llm(
    stage: str,
    messages: list[dict],
    model_role: str,
    run_ctx: RunContext,
    response_format: Any = None,
    temperature: float | None = None,
    *,
    attempt: int = 0,
    _allow_repair: bool = True,
) -> LLMResult:
    _load_env(run_ctx.resolved_root())
    if model_role not in run_ctx.config["models"]:
        raise KeyError(f"Unknown model role {model_role}")
    model = run_ctx.config["models"][model_role]
    llm_cfg = run_ctx.config["llm"]
    # The judge model rejects temperature. Leave sampling at the provider default.
    if model_role == "judge":
        requested_temperature = None
        _note_judge_sampling(run_ctx)
    elif temperature is None:
        requested_temperature = float(llm_cfg["temperature"])
    else:
        requested_temperature = float(temperature)
    max_tokens = int(llm_cfg["max_tokens"].get(stage, llm_cfg["max_tokens"]["default"]))
    prompt_hash = _content_key(model, messages, requested_temperature, response_format)
    resume_on = bool(llm_cfg.get("cache_enabled", True))
    content_on = bool(llm_cfg.get("content_cache_enabled", False))

    def _from_disk(cached: dict[str, Any], started: float, t_start: str) -> LLMResult:
        latency = time.perf_counter() - started
        record = _base_record(run_ctx, stage, model)
        record.update(
            {
                "t_start": t_start,
                "t_end": _utcnow(),
                "latency_s": latency,
                "input_tokens": int(cached.get("input_tokens") or 0),
                "output_tokens": int(cached.get("output_tokens") or 0),
                "cost_usd": 0.0,
                "cache_hit": True,
                "attempt": attempt,
                "retries": 0,
                "rate_limit_wait_s": 0.0,
                "error": None,
            }
        )
        repeated = _log_call(run_ctx, record, prompt_hash)
        return LLMResult(
            text=str(cached.get("text") or ""),
            model=model,
            input_tokens=record["input_tokens"],
            output_tokens=record["output_tokens"],
            cost_usd=0.0,
            cache_hit=True,
            would_have_cached=repeated,
            latency_s=latency,
            retries=0,
            rate_limit_wait_s=0.0,
            temperature_applied=bool(cached.get("temperature_applied", True)),
            parsed=cached.get("parsed"),
        )

    lookups: list[Path] = []
    if resume_on:
        lookups.append(_resume_path(run_ctx, _resume_key(run_ctx, stage, attempt)))
    if content_on:
        lookups.append(_content_path(run_ctx, prompt_hash))
    if lookups:
        started = time.perf_counter()
        t_start = _utcnow()
        for path in lookups:
            cached = _read_cache(path)
            if cached is not None:
                return _from_disk(cached, started, t_start)

    encoding = llm_cfg["encoding"]
    input_est = count_messages(messages, encoding, int(llm_cfg["token_overhead_per_message"]))
    input_est = int(input_est * float(llm_cfg.get("input_token_margin", 1.0)))
    estimate = cost_usd(model, input_est, max_tokens, run_ctx.config["prices"])
    provider = provider_of(model)
    _require_key(provider)
    tracker = get_budget_tracker(run_ctx.resolved_root(), run_ctx.config["budget_usd"])
    tracker.reserve(provider, estimate)

    t_start = _utcnow()
    started = time.perf_counter()
    try:
        completion, retries, wait_s, temp_applied, _used_format = _call_with_retries(
            run_ctx,
            model,
            messages,
            requested_temperature,
            max_tokens,
            response_format,
        )
    except Exception as exc:
        tracker.release(provider, estimate)
        latency = time.perf_counter() - started
        record = _base_record(run_ctx, stage, model)
        record.update(
            {
                "t_start": t_start,
                "t_end": _utcnow(),
                "latency_s": latency,
                "attempt": attempt,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        _log_call(run_ctx, record, prompt_hash)
        raise

    if completion.input_tokens == 0 and completion.output_tokens == 0 and completion.text:
        logger.warning("Stage %s returned no usage fields. Estimating tokens locally.", stage)
        completion.input_tokens = input_est
        completion.output_tokens = count_tokens(completion.text, encoding)
    actual = cost_usd(model, completion.input_tokens, completion.output_tokens, run_ctx.config["prices"])
    tracker.settle(provider, estimate, actual)
    latency = time.perf_counter() - started
    record = _base_record(run_ctx, stage, model)
    record.update(
        {
            "t_start": t_start,
            "t_end": _utcnow(),
            "latency_s": latency,
            "input_tokens": completion.input_tokens,
            "output_tokens": completion.output_tokens,
            "cost_usd": actual,
            "cache_hit": False,
            "attempt": attempt,
            "retries": retries,
            "rate_limit_wait_s": wait_s,
            "error": None,
        }
    )
    repeated = _log_call(run_ctx, record, prompt_hash)

    def _store(payload: dict[str, Any]) -> None:
        if resume_on:
            _write_cache(_resume_path(run_ctx, _resume_key(run_ctx, stage, attempt)), payload)
        if content_on:
            _write_cache(_content_path(run_ctx, prompt_hash), payload)

    parsed: Any = None
    if response_format is not None:
        try:
            parsed = extract_json(completion.text)
        except (json.JSONDecodeError, ValueError) as exc:
            if not _allow_repair:
                raise ValueError(f"JSON parse failed: {exc}") from exc
            repair_messages = list(messages) + [
                {"role": "assistant", "content": completion.text},
                {
                    "role": "user",
                    "content": (
                        "That response was not valid JSON. Return only one JSON object, "
                        "with no markdown fence and no commentary."
                    ),
                },
            ]
            repaired = call_llm(
                "json_repair",
                repair_messages,
                model_role,
                run_ctx,
                response_format=response_format,
                temperature=requested_temperature,
                attempt=attempt,
                _allow_repair=False,
            )
            if repaired.parsed is not None:
                _store(
                    {
                        "text": repaired.text,
                        "parsed": repaired.parsed,
                        "model": model,
                        "input_tokens": completion.input_tokens,
                        "output_tokens": completion.output_tokens,
                        "temperature_applied": temp_applied and repaired.temperature_applied,
                    }
                )
            return repaired

    _store(
        {
            "text": completion.text,
            "parsed": parsed,
            "model": model,
            "input_tokens": completion.input_tokens,
            "output_tokens": completion.output_tokens,
            "temperature_applied": temp_applied,
        }
    )
    return LLMResult(
        text=completion.text,
        model=model,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=actual,
        cache_hit=False,
        would_have_cached=repeated,
        latency_s=latency,
        retries=retries,
        rate_limit_wait_s=wait_s,
        temperature_applied=temp_applied,
        parsed=parsed,
    )


@contextmanager
def timed(stage: str, run_ctx: RunContext | None, **extra: Any) -> Iterator[dict[str, Any]]:
    box: dict[str, Any] = {}
    t_start = _utcnow()
    started = time.perf_counter()
    error: str | None = None
    try:
        yield box
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        latency = time.perf_counter() - started
        box["latency_s"] = latency
        if run_ctx is not None:
            record = {
                "run_id": run_ctx.run_id,
                "patent_id": run_ctx.patent_id,
                "condition": run_ctx.condition,
                "iteration": run_ctx.iteration,
                "stage": stage,
                "t_start": t_start,
                "t_end": _utcnow(),
                "latency_s": latency,
                "error": error,
            }
            record.update(extra)
            append_jsonl(run_ctx.run_dir() / "local.jsonl", record)
