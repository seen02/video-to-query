"""VLM 토큰 집계·예상 비용 계산 테스트 (네트워크 없음)."""

from datetime import date
from types import SimpleNamespace as NS

from src.stage1_video.pricing import add_response_usage, format_usage_text, get_price, new_usage, summarize_cost


def _resp(prompt, completion, total=None, reasoning=None):
    details = NS(reasoning_tokens=reasoning) if reasoning is not None else None
    return NS(usage=NS(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total, completion_tokens_details=details))


def test_thinking_tokens_from_total_are_billed_as_output():
    acc = new_usage()
    add_response_usage(acc, _resp(1000, 200, total=1800))  # Gemini: thinking 600은 total에만 반영
    s = summarize_cost(acc, "gemini", "gemini-4-hydrogen")
    assert (s["prompt_tokens"], s["completion_tokens"], s["thinking_tokens"]) == (1000, 200, 600)
    # 1000 * 1.50 + 800 * 7.50 = 7500 / 1M
    assert s["cost_usd"] == 0.0075
    assert s["cost_krw"] == round(0.0075 * s["usd_krw_rate"], 2)


def test_reasoning_inside_completion_is_split_without_double_billing():
    acc = new_usage()
    add_response_usage(acc, _resp(1000, 800, total=1800, reasoning=600))
    s = summarize_cost(acc, "gemini", "gemini-4-hydrogen")
    assert (s["completion_tokens"], s["thinking_tokens"]) == (200, 600)
    assert s["cost_usd"] == 0.0075


def test_multiple_calls_accumulate_and_missing_usage_is_noted():
    acc = new_usage()
    add_response_usage(acc, _resp(100, 10, total=110))
    add_response_usage(acc, _resp(100, 10, total=110))
    add_response_usage(acc, NS(usage=None))
    s = summarize_cost(acc, "gemini", "gemini-3.5-flash-lite")
    assert s["calls"] == 3 and s["prompt_tokens"] == 200
    assert "usage 누락 1회" in s["cost_note"]


def test_prices_local_unknown_and_dated():
    assert get_price("ollama", "gemma3:12b") == (0.0, 0.0)
    assert get_price("gemini", "gemma-4-31b-it") is None
    assert get_price("openai", "gpt-4.1") is None
    assert get_price("gemini", "gemini-3.8-flash", date(2026, 12, 31)) == (0.75, 3.75)
    assert get_price("gemini", "gemini-3.8-flash", date(2027, 1, 1)) == (1.50, 7.50)


def test_format_usage_text():
    acc = new_usage()
    add_response_usage(acc, _resp(1234, 210, total=2084))
    text = format_usage_text(summarize_cost(acc, "gemini", "gemini-4-hydrogen"))
    assert text.startswith("gemini / gemini-4-hydrogen · 입력 1,234 · 출력 210 (+추론 640) 토큰 · 약 $")
    gemma = format_usage_text(summarize_cost(acc, "gemini", "gemma-4-31b-it"))
    assert "Gemma 유료 단가 없음" in gemma
    assert "과금 없음" in format_usage_text(summarize_cost(acc, "ollama", "gemma3:12b"))
    assert format_usage_text(None) == "VLM 미호출"
