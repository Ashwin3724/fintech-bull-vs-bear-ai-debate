"""
LLM API abstraction: supports real OpenAI-compatible endpoint via env key,
falls back to high-quality deterministic mock responses for portfolio demos.
"""

import os
import json
import hashlib
from typing import List, Dict, Any, Optional

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


class LLMClient:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
        self.base_url = os.getenv("LLM_BASE_URL")
        self.client = None
        if self.api_key and HAS_OPENAI:
            kwargs = {"api_key": self.api_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self.client = OpenAI(**kwargs)

    @property
    def is_live(self) -> bool:
        return self.client is not None

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.7, max_tokens: int = 600) -> str:
        if self.client:
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                return self._mock_response(messages, error=str(e))
        return self._mock_response(messages)

    def _mock_response(self, messages: List[Dict[str, str]], error: Optional[str] = None) -> str:
        system = ""
        user = ""
        for m in messages:
            if m["role"] == "system":
                system += m["content"] + " "
            elif m["role"] == "user":
                user += m["content"] + " "

        key = hashlib.md5((system + user).encode()).hexdigest()[:8]
        is_bull = "bull" in system.lower() or "bullish" in system.lower()
        is_bear = "bear" in system.lower() or "bearish" in system.lower()
        is_judge = "judge" in system.lower() or "verdict" in system.lower()

        ticker = "the stock"
        for t in ["AAPL", "MSFT", "TSLA", "NVDA", "JPM", "AMZN", "GOOGL", "META"]:
            if t in user.upper():
                ticker = t
                break

        if is_judge:
            return (
                f"**Verdict: CAUTIOUSLY BULLISH (mock)**\n\n"
                f"After weighing both sides on {ticker}, the bull case on growth and product momentum "
                f"slightly outweighs the bear concerns on valuation and near-term risks. "
                f"Key swing factors: execution on AI roadmap and macro liquidity. "
                f"Position sizing should remain moderate; a 5-8% portfolio weight is reasonable "
                f"with a stop below recent support. (Mock mode – set OPENAI_API_KEY for live debate.) "
                f"[ref:{key}]"
            )
        if is_bull:
            return (
                f"**Bull Case for {ticker}**\n\n"
                f"1. **Growth runway**: Product cycle and market share gains support multi-year revenue expansion.\n"
                f"2. **Margin structure**: Operating leverage is visible as scale improves; FCF conversion remains healthy.\n"
                f"3. **Sentiment & flows**: Recent news tone is constructive and institutional positioning has room to increase.\n"
                f"4. **Valuation context**: While not cheap, growth-adjusted multiples are justified by earnings trajectory.\n\n"
                f"Risks exist, but the asymmetry still favors the upside over a 6–12 month horizon. "
                f"(Mock response – provide OPENAI_API_KEY for live LLM.) [ref:{key}]"
            )
        if is_bear:
            return (
                f"**Bear Case for {ticker}**\n\n"
                f"1. **Valuation risk**: Multiples leave little margin of safety if growth decelerates.\n"
                f"2. **Execution & competition**: Any slip in product cadence or share loss would be punished quickly.\n"
                f"3. **Macro / rates**: Higher-for-longer rates compress multiples for long-duration growth names.\n"
                f"4. **News skew**: Mixed headlines already show soft spots (regional demand, regulatory overhang).\n\n"
                f"Downside scenarios are under-priced relative to the optimistic consensus. "
                f"(Mock response – provide OPENAI_API_KEY for live LLM.) [ref:{key}]"
            )
        return (
            f"Analysis for {ticker}: balanced view required. "
            f"Data points on price action, fundamentals, and news sentiment should be weighed carefully. "
            f"(Mock mode) [ref:{key}]"
        )
