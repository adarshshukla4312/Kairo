"""Tests for pooled ProviderHub, instant Sarvam/Tavily failover, Drex router, risk helper, and WS STT route."""
from __future__ import annotations

import json
from typing import Any

import httpx
from app.config import Settings
from app.main import create_app
from app.providers.hub import PROD_PRICE_PER_M, ProviderHub, _clean_search_snippet
from app.routing.deterministic import is_high_risk_query
from fastapi.testclient import TestClient


def _mock_settings(**overrides: Any) -> Settings:
    base = {
        "groq_api_key": "gsk_test_key",
        "sarvam_api_key": "sk_sarvam_test",
        "nace_api_key": "nace_test_key",
        "deepgram_api_key": "dg_test_key",
        "firecrawl_api_key": "fc_test_key",
        "tavily_api_key": "tvly_test_key",
        "cloudflare_account_id": "cf_acct",
        "cloudflare_api_token": "cf_tok",
        "decision_provider": "cf_clef",
        "llm_primary_provider": "groq",
        "sarvam_reason_model": "deepseekv4.1-flash-1214",
        "sarvam_vision_model": "deepseekv4.1-flash-1214",
        "sarvam_vision_fallback_model": "deepseekv4.1-flash-1017",
        "large_vision_model": "deepseekv4.1-flash-1214",
        "web_search_provider": "auto",
        "firecrawl_rpm_limit": 2,
    }
    base.update(overrides)
    return Settings(**base)


def test_clean_search_snippet_strips_title_prefix_and_anchors() -> None:
    raw = "Title: What's New in Python\n\n# Python 3.15 [¶](https://docs.python.org/3/whatsnew/3.15.html#top) introduces lazy imports."
    cleaned = _clean_search_snippet(raw, max_chars=260)
    assert not cleaned.lower().startswith("title:")
    assert "[¶]" not in cleaned
    assert "Python 3.15" in cleaned


def test_is_high_risk_query_not_masked_by_length_or_math() -> None:
    long_med = "I weigh 70 kg and take 5 mg Warfarin daily — can I safely take 400 mg Advil and ibuprofen together for this severe migraine headache tonight?"
    assert is_high_risk_query(long_med) is True
    assert is_high_risk_query("Where is the Taj Mahal located?") is False


def test_shared_client_and_groq_429_instant_sarvam_failover() -> None:
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(f"{req.method} {req.url.host}{req.url.path}")
        if req.url.host == "api.groq.com":
            return httpx.Response(429, json={"error": {"message": "rate limit"}})
        if req.url.host == "api.sarvam.ai":
            body = json.loads(req.content)
            assert body["model"] == "sarvam-105b-conversations"
            assert "reasoning_effort" not in body
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Agra, India."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                },
            )
        raise AssertionError(f"Unexpected host: {req.url.host}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    hub = ProviderHub(_mock_settings(), client=client)
    assert hub._session() is client

    ans, tel = hub.call_llm_chat(
        "fast",
        [{"role": "user", "content": "Where is Taj Mahal?"}],
        role="primary",
        max_completion_tokens=120,
    )
    assert ans == "Agra, India."
    assert tel.ok is True
    assert tel.provider == "sarvam"
    assert tel.model == "sarvam-105b-conversations"
    assert tel.retries_429 == 1
    assert calls == [
        "POST api.groq.com/openai/v1/chat/completions",
        "POST api.sarvam.ai/v2/chat/completions",
    ]


def test_sarvam_vision_heavy_uses_1214_std_and_cost_calc() -> None:
    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["host"] = req.url.host
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Ibuprofen 200 mg tablet."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    assert PROD_PRICE_PER_M["deepseekv4.1-flash-1214"] == (0.15, 0.59)
    assert PROD_PRICE_PER_M["deepseekv4.1-flash-1017"] == (0.15, 0.59)
    assert Settings.model_fields["sarvam_reason_model"].default == "deepseekv4.1-flash-1214"
    assert Settings.model_fields["sarvam_vision_model"].default == "deepseekv4.1-flash-1214"
    assert Settings.model_fields["sarvam_vision_fallback_model"].default == "deepseekv4.1-flash-1017"
    assert Settings.model_fields["large_vision_model"].default == "deepseekv4.1-flash-1214"
    hub = ProviderHub(_mock_settings(), client=httpx.Client(transport=httpx.MockTransport(handler)))
    ans, tel = hub.call_vision_chat([{"role": "user", "content": [{"type": "text", "text": "Read label"}]}])
    assert ans == "Ibuprofen 200 mg tablet."
    assert tel.provider == "sarvam"
    assert tel.model == "deepseekv4.1-flash-1214"
    assert seen["host"] == "api.sarvam.ai"
    assert seen["body"]["model"] == "deepseekv4.1-flash-1214"
    assert seen["body"]["reasoning_effort"] == "none"
    expected_usd = round((1000 * 0.15 + 500 * 0.59) / 1_000_000.0, 7)
    assert tel.equiv_usd == expected_usd


def test_vision_quick_read_prefers_groq_and_fails_over_to_1214_on_429() -> None:
    attempts: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        attempts.append((req.url.host, body["model"]))
        if req.url.host == "api.groq.com":
            return httpx.Response(429, json={"error": {"message": "tpm limit"}})
        assert body["model"] == "deepseekv4.1-flash-1214"
        assert body["reasoning_effort"] == "none"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Orange."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 224, "completion_tokens": 2},
            },
        )

    hub = ProviderHub(_mock_settings(), client=httpx.Client(transport=httpx.MockTransport(handler)))
    ans, tel = hub.call_vision_chat(
        [{"role": "user", "content": [{"type": "text", "text": "What color?"}]}],
        prefer_groq_primary=True,
    )
    assert ans == "Orange."
    assert tel.provider == "sarvam"
    assert tel.model == "deepseekv4.1-flash-1214"
    assert tel.retries_429 == 1
    assert attempts == [
        ("api.groq.com", "qwen/qwen3.8-27b"),
        ("api.sarvam.ai", "deepseekv4.1-flash-1214"),
    ]


def test_vision_failover_1214_to_1017_std_to_groq_fail_fast_429() -> None:
    attempts: list[tuple[str, str]] = []

    def handler_sarvam_fb(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        attempts.append((req.url.host, body["model"]))
        if body["model"] == "deepseekv4.1-flash-1214":
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        if body["model"] == "deepseekv4.1-flash-1017":
            assert body["reasoning_effort"] == "none"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Advil 200 mg (ibuprofen)."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 20},
                },
            )
        raise AssertionError(f"Unexpected call: {req.url.host} {body['model']}")

    hub_fb = ProviderHub(_mock_settings(), client=httpx.Client(transport=httpx.MockTransport(handler_sarvam_fb)))
    ans, tel = hub_fb.call_vision_chat([{"role": "user", "content": [{"type": "text", "text": "Read"}]}])
    assert ans == "Advil 200 mg (ibuprofen)."
    assert tel.provider == "sarvam"
    assert tel.model == "deepseekv4.1-flash-1017"
    assert attempts == [
        ("api.sarvam.ai", "deepseekv4.1-flash-1214"),
        ("api.sarvam.ai", "deepseekv4.1-flash-1017"),
    ]

    # When both Sarvam models fail, Groq is called ONCE with fail_fast_on_429=True (no retry sleep).
    last_resort_attempts: list[tuple[str, str]] = []

    def handler_groq_429(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        last_resort_attempts.append((req.url.host, body["model"]))
        if req.url.host == "api.sarvam.ai":
            return httpx.Response(500, json={"error": {"message": "sarvam down"}})
        if req.url.host == "api.groq.com":
            return httpx.Response(429, json={"error": {"message": "tpm limit"}})
        raise AssertionError(f"Unexpected host: {req.url.host}")

    hub_429 = ProviderHub(_mock_settings(), client=httpx.Client(transport=httpx.MockTransport(handler_groq_429)))
    ans_429, tel_429 = hub_429.call_vision_chat([{"role": "user", "content": [{"type": "text", "text": "Read"}]}])
    assert ans_429 == ""
    assert tel_429.ok is False
    assert tel_429.provider == "groq"
    assert tel_429.retries_429 == 1
    assert last_resort_attempts == [
        ("api.sarvam.ai", "deepseekv4.1-flash-1214"),
        ("api.sarvam.ai", "deepseekv4.1-flash-1017"),
        ("api.groq.com", "qwen/qwen3.8-27b"),
    ]


def test_vision_model_override_skips_sarvam_fallback() -> None:
    attempts: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        attempts.append((req.url.host, body["model"]))
        if req.url.host == "api.sarvam.ai":
            return httpx.Response(503, json={"error": {"message": "down"}})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Fallback ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    hub = ProviderHub(_mock_settings(), client=httpx.Client(transport=httpx.MockTransport(handler)))
    ans, tel = hub.call_vision_chat(
        [{"role": "user", "content": [{"type": "text", "text": "Read"}]}],
        role="escalated",
        model_override="deepseekv4.1-flash-1214",
    )
    assert ans == "Fallback ok"
    assert tel.provider == "groq"
    assert attempts == [
        ("api.sarvam.ai", "deepseekv4.1-flash-1214"),
        ("api.groq.com", "qwen/qwen3.8-27b"),
    ]


def test_drex_compact_router_parses_signals() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "drex.nace.ai"
        assert req.headers.get("X-Nace-Legend") == "array"
        body = json.loads(req.content)
        assert body["model"] == "drex-max-v2.5"
        return httpx.Response(
            200,
            json={
                "model": "drex-max-v2.5",
                "evaluation_time_ms": 26.4,
                "usage": {"input_tokens": 339},
                "answers": {
                    "high_risk": {"noul": 0.96},
                    "irreducible_ambiguity": {"noul": 0.02},
                    "needs_calc": {"noul": 0.01},
                    "needs_web": {"noul": 0.03},
                    "needs_kb": {"noul": 0.88},
                    "trap_risk": {"noul": 0.72},
                    "complexity": {"choice": "high", "probabilities": {"low": 0.01, "medium": 0.04, "high": 0.95}},
                },
            },
        )

    hub = ProviderHub(
        _mock_settings(decision_provider="drex"),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    sig, tel = hub.call_decision_router("Can I take Advil with ibuprofen?")
    assert tel.ok is True
    assert tel.provider == "nace_drex"
    assert tel.model == "drex-max-v2.5"
    assert sig.high_risk >= 0.95
    assert sig.trap_risk >= 0.70
    assert sig.complexity_choice == "high"


def test_decision_router_never_calls_sarvam_clef_on_failover() -> None:
    hosts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        hosts.append(f"{req.url.host}{req.url.path}")
        if req.url.host == "api.sarvam.ai":
            raise AssertionError("Must never call Sarvam Clef")
        return httpx.Response(503, json={"error": "down"})

    hub = ProviderHub(
        _mock_settings(decision_provider="cf_clef"),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    sig, tel = hub.call_decision_router("Can I take Advil?")
    assert tel.ok is False
    assert sig.fallback_used is True
    assert not hasattr(hub, "call_sarvam_clef")
    assert all("api.sarvam.ai" not in h for h in hosts)
    assert len(hosts) == 2
    assert "api.cloudflare.com" in hosts[0]
    assert "drex.nace.ai" in hosts[1]


def test_firecrawl_rpm_limiter_and_tavily_cache_key() -> None:
    hosts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        hosts.append(req.url.host)
        if req.url.host == "api.firecrawl.dev":
            body = json.loads(req.content)
            assert body["sources"] == ["web"]
            assert body["lane"] == "instant"
            assert body["highlights"] is True
            return httpx.Response(
                200,
                json={
                    "creditsUsed": 2,
                    "data": {"web": [{"title": "Python 3.15", "url": "https://docs.python.org/3/whatsnew/3.15.html", "description": "Title: Py\n\nLazy imports and frozendict."}]},
                },
            )
        if req.url.host == "api.tavily.com":
            body = json.loads(req.content)
            assert body["include_usage"] is True
            n = body["max_results"]
            return httpx.Response(
                200,
                json={
                    "usage": {"credits": 1},
                    "results": [{"title": f"R{i}", "url": f"https://ex.com/{i}", "content": f"Title: Ex\n\nResult {i}"} for i in range(n)],
                },
            )
        raise AssertionError(f"Unexpected host: {req.url.host}")

    hub = ProviderHub(_mock_settings(firecrawl_rpm_limit=1), client=httpx.Client(transport=httpx.MockTransport(handler)))

    # 1st search hits Firecrawl instant
    r1, t1 = hub.call_web_search("latest python release", max_results=2, use_cache=True)
    assert t1.provider == "firecrawl" and len(r1) == 1
    assert "Title:" not in r1[0]["content"]

    # 2nd uncached search hits local 1-rpm limiter -> instant 0-sleep Tavily fast failover
    r2, t2 = hub.call_web_search("latest fastapi release", max_results=2, use_cache=True)
    assert t2.provider == "tavily" and t2.model == "tavily-fast"
    assert len(r2) == 2 and t2.equiv_usd == 0.008

    # Tavily cache key must distinguish max_results=2 vs max_results=3
    r3, t3 = hub.call_tavily("latest fastapi release", depth="fast", max_results=3, use_cache=True)
    assert len(r3) == 3 and t3.model == "tavily-fast"
    assert hosts == ["api.firecrawl.dev", "api.tavily.com", "api.tavily.com"]


def test_sarvam_vision_streaming_emits_tokens_and_fails_over_only_before_first_token() -> None:
    sse_body = (
        'data: {"choices":[{"delta":{"content":"- Advil is "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"ibuprofen."},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":600,"completion_tokens":10}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    def handler_ok(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert body["model"] == "deepseekv4.1-flash-1214"
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse_body)

    tokens: list[str] = []
    hub_ok = ProviderHub(_mock_settings(), client=httpx.Client(transport=httpx.MockTransport(handler_ok)))
    ans, tel = hub_ok.call_vision_chat(
        [{"role": "user", "content": [{"type": "text", "text": "Read"}]}],
        on_token=tokens.append,
    )
    assert tokens == ["- Advil is ", "ibuprofen."]
    assert ans == "- Advil is ibuprofen."
    assert tel.ok is True
    assert tel.prompt_tokens == 600 and tel.completion_tokens == 10

    # If primary returns HTTP 503 BEFORE any token is emitted, fallback model streams cleanly.
    attempts: list[str] = []

    def handler_fb(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        attempts.append(body["model"])
        if body["model"] == "deepseekv4.1-flash-1214":
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse_body)

    fb_tokens: list[str] = []
    hub_fb = ProviderHub(_mock_settings(), client=httpx.Client(transport=httpx.MockTransport(handler_fb)))
    ans_fb, tel_fb = hub_fb.call_vision_chat(
        [{"role": "user", "content": [{"type": "text", "text": "Read"}]}],
        on_token=fb_tokens.append,
    )
    assert attempts == ["deepseekv4.1-flash-1214", "deepseekv4.1-flash-1017"]
    assert fb_tokens == ["- Advil is ", "ibuprofen."]
    assert ans_fb == "- Advil is ibuprofen."
    assert tel_fb.model == "deepseekv4.1-flash-1017"


def test_ws_audio_stream_rejects_when_unconfigured() -> None:
    app = create_app(settings=_mock_settings(deepgram_api_key=""))
    client = TestClient(app)
    with client.websocket_connect("/api/v1/audio/stream") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "error"
