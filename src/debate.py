"""
Bull vs Bear multi-agent debate engine + Judge.
"""

from typing import Dict, Any, List
from .llm import LLMClient
from .data_fetcher import get_full_context


BULL_SYSTEM = """You are a sharp, data-driven Bullish equity analyst. 
Your job is to make the strongest possible bull case for the given stock using the provided price data, fundamentals, and news sentiment.
Be specific: reference numbers (PE, growth, price change, sentiment scores). Structure your argument clearly. Stay professional and concise (250-400 words)."""

BEAR_SYSTEM = """You are a sharp, data-driven Bearish equity analyst.
Your job is to make the strongest possible bear case for the given stock using the provided price data, fundamentals, and news sentiment.
Be specific: reference numbers and risks. Structure your argument clearly. Stay professional and concise (250-400 words)."""

JUDGE_SYSTEM = """You are an impartial portfolio manager and debate judge.
You will receive a Bull case and a Bear case for a stock, plus the underlying data summary.
Deliver a clear verdict: BULLISH, BEARISH, or NEUTRAL/CAUTIOUS, with a short conviction level (High/Medium/Low).
Explain the 2-3 decisive factors that tipped the scale. Give a practical recommendation (position size guidance or wait-and-see).
Keep it under 300 words. Be direct."""


def _format_context(ctx: Dict[str, Any]) -> str:
    lines = [
        f"Ticker: {ctx.get('ticker')}",
        f"Name: {ctx.get('name')}",
        f"Price: {ctx.get('price')} ({ctx.get('change_pct')}% last change)",
        f"Sector: {ctx.get('sector')}",
        f"P/E: {ctx.get('pe')}",
        f"EPS: {ctx.get('eps')}",
    ]
    if ctx.get("revenue_growth") is not None:
        lines.append(f"Revenue growth: {ctx.get('revenue_growth')}")
    if ctx.get("profit_margin") is not None:
        lines.append(f"Profit margin: {ctx.get('profit_margin')}")
    news = ctx.get("news") or {}
    lines.append(f"Avg news sentiment: {news.get('avg_sentiment')}")
    for h in (news.get("headlines") or [])[:4]:
        lines.append(f"  - {h.get('headline')} (sent={h.get('sentiment')})")
    return "\n".join(lines)


class DebateEngine:
    def __init__(self, llm: LLMClient = None):
        self.llm = llm or LLMClient()

    def run(self, ticker: str) -> Dict[str, Any]:
        ctx = get_full_context(ticker)
        context_text = _format_context(ctx)

        user_prompt = f"Here is the current data for the stock:\n\n{context_text}\n\nMake your case."

        bull_messages = [
            {"role": "system", "content": BULL_SYSTEM},
            {"role": "user", "content": user_prompt}
        ]
        bull_arg = self.llm.chat(bull_messages, temperature=0.7)

        bear_messages = [
            {"role": "system", "content": BEAR_SYSTEM},
            {"role": "user", "content": user_prompt}
        ]
        bear_arg = self.llm.chat(bear_messages, temperature=0.7)

        judge_user = (
            f"Data summary:\n{context_text}\n\n"
            f"--- BULL CASE ---\n{bull_arg}\n\n"
            f"--- BEAR CASE ---\n{bear_arg}\n\n"
            f"Deliver your verdict and recommendation."
        )
        judge_messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": judge_user}
        ]
        verdict = self.llm.chat(judge_messages, temperature=0.4, max_tokens=500)

        return {
            "ticker": ctx.get("ticker"),
            "context": ctx,
            "bull": bull_arg,
            "bear": bear_arg,
            "verdict": verdict,
            "llm_mode": "live" if self.llm.is_live else "mock"
        }
