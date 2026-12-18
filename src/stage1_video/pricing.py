"""VLM 호출 토큰 사용량 집계와 예상 비용 계산.

단가: Gemini API 유료(paid) 등급 Standard, USD / 1M tokens
출처: https://ai.google.dev/gemini-api/docs/pricing (2026-12-17 확인)
- 출력 단가는 thinking(추론) 토큰을 포함합니다.
- 이미지 입력은 텍스트와 같은 입력 단가로 과금됩니다.
- 실제 청구액은 AI Studio 결제 화면 기준이며, 여기 값은 리포트용 추정치입니다.
"""

from __future__ import annotations

from datetime import date
import os
from typing import Any

# model -> (입력 단가, 출력 단가)  [USD / 1M tokens]
_PRICES_USD_PER_M: dict[str, tuple[float, float]] = {
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}
# 2026-12-31까지 할인가, 2027-01-01부터 정가
_GEMINI_38_FLASH = {"until_2026": (0.75, 3.75), "from_2027": (1.50, 7.50)}

# 결제 화면의 "$10 크레딧 = ₩1.34만" 기준 환율. 환경변수 USD_KRW_RATE로 변경
USD_KRW_RATE = float(os.getenv("USD_KRW_RATE", "1340"))


def get_price(provider: str, model: str, on: date | None = None) -> tuple[float, float] | None:
    """(입력, 출력) USD/1M tokens. 로컬(ollama)은 (0, 0), 단가 미등록 모델은 None."""
    if provider == "ollama":
        return (0.0, 0.0)
    if provider != "gemini":
        return None
    if model == "gemini-3.8-flash":
        on = on or date.today()
        return _GEMINI_38_FLASH["until_2026" if on < date(2027, 1, 1) else "from_2027"]
    return _PRICES_USD_PER_M.get(model)


def new_usage() -> dict[str, Any]:
    return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "thinking_tokens": 0, "total_tokens": 0, "missing_calls": 0}


def add_response_usage(acc: dict[str, Any], response: Any) -> None:
    """OpenAI 호환 응답의 usage를 누적합니다.

    Gemini OpenAI 호환 엔드포인트는 thinking 토큰을 completion_tokens에 넣지 않고 total_tokens에만
    반영할 수 있으므로, thinking = total - prompt - completion 으로 계산합니다(과금 출력 = completion + thinking).
    """
    acc["calls"] += 1
    usage = getattr(response, "usage", None)
    if usage is None:
        acc["missing_calls"] += 1
        return
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    total = int(getattr(usage, "total_tokens", 0) or 0) or (prompt + completion)
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = int(getattr(details, "reasoning_tokens", 0) or 0) if details is not None else 0
    thinking = max(total - prompt - completion, 0)
    if thinking == 0 and reasoning and reasoning < completion:
        # completion_tokens 안에 reasoning이 포함된 형태 -> 표시용으로만 분리 (과금 출력 합계는 동일)
        completion -= reasoning
        thinking = reasoning
    acc["prompt_tokens"] += prompt
    acc["completion_tokens"] += completion
    acc["thinking_tokens"] += thinking
    acc["total_tokens"] += prompt + completion + thinking


def summarize_cost(acc: dict[str, Any], provider: str, model: str, on: date | None = None) -> dict[str, Any]:
    """누적 사용량에 예상 비용(USD/KRW)을 붙여 반환합니다."""
    out = dict(acc)
    out["provider"] = provider
    out["model"] = model
    price = get_price(provider, model, on)
    if price is None:
        note = "요금표에 Gemma 유료 단가 없음 (무료 등급은 무료)" if model.startswith("gemma-") else "단가 미등록 모델"
        out.update({"price_usd_per_m": None, "cost_usd": None, "cost_krw": None, "cost_note": note})
        return out
    p_in, p_out = price
    billable_out = acc["completion_tokens"] + acc["thinking_tokens"]
    cost = (acc["prompt_tokens"] * p_in + billable_out * p_out) / 1_000_000
    out.update(
        {
            "price_usd_per_m": {"input": p_in, "output": p_out},
            "cost_usd": round(cost, 6),
            "cost_krw": round(cost * USD_KRW_RATE, 2),
            "usd_krw_rate": USD_KRW_RATE,
            "cost_note": "로컬 실행(과금 없음)" if provider == "ollama" else "유료 등급 표준 단가 기준 추정치",
        }
    )
    if acc.get("missing_calls"):
        out["cost_note"] += f" · usage 누락 {acc['missing_calls']}회 제외"
    return out


def format_usage_text(usage: dict[str, Any] | None) -> str:
    """리포트 한 줄 요약. 예: 'gemini / gemini-4-hydrogen · 입력 1,234 · 출력 210 (+추론 640) 토큰 · 약 $0.0082 (₩11)'"""
    if not usage or not usage.get("calls"):
        return "VLM 미호출"
    head = f"{usage['provider']} / {usage['model']}"
    tok = f"입력 {usage['prompt_tokens']:,} · 출력 {usage['completion_tokens']:,}"
    if usage.get("thinking_tokens"):
        tok += f" (+추론 {usage['thinking_tokens']:,})"
    tok += " 토큰"
    if usage.get("cost_usd") is None:
        cost = usage.get("cost_note") or "비용 미산정"
    elif usage["provider"] == "ollama":
        cost = "과금 없음 (로컬)"
    else:
        cost = f"약 ${usage['cost_usd']:.4f} (₩{usage['cost_krw']:,.0f})"
    return f"{head} · {tok} · {cost}"
