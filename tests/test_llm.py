import copy

import pytest

from patentagent.config import load_config
from patentagent.llm import BudgetExceeded, RunContext, call_llm, reset_budget_trackers, timed


@pytest.fixture
def config():
    cfg = copy.deepcopy(load_config())
    cfg["llm"]["backoff_base_s"] = 0.0
    cfg["llm"]["backoff_max_s"] = 0.0
    cfg["llm"]["jitter_s"] = 0.0
    cfg["llm"]["max_retries"] = 2
    return cfg


@pytest.fixture
def ctx(tmp_path, config, monkeypatch):
    reset_budget_trackers()
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")
    return RunContext(run_id="unit", config=config, root=tmp_path, patent_id="p1", condition="naive", iteration=1)


def _ok(text="A device comprising: a sensor.", input_tokens=1000, output_tokens=1000):
    return type("C", (), {"text": text, "input_tokens": input_tokens, "output_tokens": output_tokens})()


def test_cost_uses_config_prices_and_logs(ctx, monkeypatch):
    monkeypatch.setattr("patentagent.llm.dispatch_completion", lambda *args, **kwargs: _ok())
    result = call_llm("naive_refine", [{"role": "user", "content": "hello"}], "generator", ctx)
    assert result.cost_usd == pytest.approx(0.002)
    assert result.cache_hit is False
    line = (ctx.run_dir() / "calls.jsonl").read_text(encoding="utf-8")
    for field in (
        "run_id",
        "patent_id",
        "condition",
        "iteration",
        "stage",
        "model",
        "t_start",
        "t_end",
        "latency_s",
        "input_tokens",
        "output_tokens",
        "cost_usd",
        "cache_hit",
        "would_have_cached",
        "retries",
        "rate_limit_wait_s",
        "error",
    ):
        assert f'"{field}"' in line


def test_cache_hit_costs_zero(ctx, monkeypatch):
    calls = {"n": 0}

    def fake(*args, **kwargs):
        calls["n"] += 1
        return _ok()

    monkeypatch.setattr("patentagent.llm.dispatch_completion", fake)
    first = call_llm("naive_refine", [{"role": "user", "content": "same"}], "generator", ctx)
    second = call_llm("naive_refine", [{"role": "user", "content": "same"}], "generator", ctx)
    assert calls["n"] == 1
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.cost_usd == 0


def test_later_iteration_repeats_the_api_call(ctx, monkeypatch):
    calls = {"n": 0}

    def fake(*args, **kwargs):
        calls["n"] += 1
        return _ok(text=f"claim {calls['n']}")

    monkeypatch.setattr("patentagent.llm.dispatch_completion", fake)
    messages = [{"role": "user", "content": "same"}]
    first = call_llm("naive_refine", messages, "generator", ctx)
    second = call_llm("naive_refine", messages, "generator", ctx.child(iteration=2))
    assert calls["n"] == 2
    assert first.would_have_cached is False
    assert second.cache_hit is False
    assert second.would_have_cached is True


def test_content_cache_flag_reuses_a_repeated_prompt(ctx, monkeypatch):
    ctx.config["llm"]["content_cache_enabled"] = True
    calls = {"n": 0}

    def fake(*args, **kwargs):
        calls["n"] += 1
        return _ok()

    monkeypatch.setattr("patentagent.llm.dispatch_completion", fake)
    messages = [{"role": "user", "content": "same"}]
    call_llm("naive_refine", messages, "generator", ctx)
    second = call_llm("naive_refine", messages, "generator", ctx.child(iteration=2))
    assert calls["n"] == 1
    assert second.cache_hit is True
    assert second.cost_usd == 0


def test_judge_uses_default_temperature(ctx, monkeypatch):
    seen = {}

    def fake(model, messages, temperature, max_tokens, response_format):
        seen["temperature"] = temperature
        return _ok(text='{"winner": "tie"}', input_tokens=20, output_tokens=10)

    monkeypatch.setattr("patentagent.llm.dispatch_completion", fake)
    result = call_llm(
        "judge",
        [{"role": "user", "content": "compare"}],
        "judge",
        ctx.child(condition="score_guided_vs_single", iteration=1),
        response_format={"type": "json_object"},
    )
    assert seen["temperature"] is None
    assert result.temperature_applied is False
    meta = (ctx.run_dir() / "metadata.json").read_text(encoding="utf-8")
    assert "default_temperature" in meta


def test_budget_blocks_before_dispatch(ctx, monkeypatch):
    ctx.config["budget_usd"] = {"openai": 0.0, "anthropic": 0.0}
    ctx.config["llm"]["cache_enabled"] = False
    reset_budget_trackers()
    calls = {"n": 0}
    monkeypatch.setattr(
        "patentagent.llm.dispatch_completion",
        lambda *args, **kwargs: calls.__setitem__("n", calls["n"] + 1),
    )
    with pytest.raises(BudgetExceeded):
        call_llm("naive_refine", [{"role": "user", "content": "hello"}], "generator", ctx)
    assert calls["n"] == 0


def test_retries_rate_limit(ctx, monkeypatch):
    ctx.config["llm"]["cache_enabled"] = False
    state = {"n": 0}

    def fake(*args, **kwargs):
        state["n"] += 1
        if state["n"] == 1:
            exc = RuntimeError("rate limit")
            exc.status_code = 429
            raise exc
        return _ok(input_tokens=10, output_tokens=5)

    monkeypatch.setattr("patentagent.llm.dispatch_completion", fake)
    result = call_llm("naive_refine", [{"role": "user", "content": "hello"}], "generator", ctx)
    assert result.retries == 1
    assert result.output_tokens == 5
    assert ctx.stats["n_429"] == 1


def test_temperature_rejection_retries_without_it(ctx, monkeypatch):
    ctx.config["llm"]["cache_enabled"] = False

    def fake(model, messages, temperature, max_tokens, response_format):
        if temperature is not None:
            raise RuntimeError("unsupported parameter: temperature")
        return _ok(text="ok", input_tokens=8, output_tokens=2)

    monkeypatch.setattr("patentagent.llm.dispatch_completion", fake)
    result = call_llm("naive_refine", [{"role": "user", "content": "hello"}], "generator", ctx)
    assert result.temperature_applied is False
    meta = (ctx.run_dir() / "metadata.json").read_text(encoding="utf-8")
    assert "temperature_not_applied" in meta


def test_json_repair(ctx, monkeypatch):
    ctx.config["llm"]["cache_enabled"] = False
    state = {"n": 0}

    def fake(*args, **kwargs):
        state["n"] += 1
        if state["n"] == 1:
            return _ok(text="not json", input_tokens=12, output_tokens=4)
        return _ok(text='{"ok": true}', input_tokens=12, output_tokens=6)

    monkeypatch.setattr("patentagent.llm.dispatch_completion", fake)
    result = call_llm(
        "compliance",
        [{"role": "user", "content": "check"}],
        "generator",
        ctx,
        response_format={"type": "json_object"},
    )
    assert result.parsed == {"ok": True}
    assert state["n"] == 2


def test_timed_writes_local(ctx):
    with timed("parse", ctx):
        pass
    text = (ctx.run_dir() / "local.jsonl").read_text(encoding="utf-8")
    assert '"stage": "parse"' in text
    assert '"latency_s"' in text
