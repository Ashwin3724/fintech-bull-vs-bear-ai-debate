"""
Tests for Bull vs Bear debate system.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_fetcher import fetch_quote, fetch_news_sentiment, get_full_context
from src.llm import LLMClient
from src.debate import DebateEngine


def test_fetch_quote_mock():
    q = fetch_quote("AAPL")
    assert q["ticker"] == "AAPL"
    assert "price" in q
    assert "history" in q
    assert q["source"] in ("yfinance", "mock")


def test_fetch_news():
    n = fetch_news_sentiment("NVDA")
    assert "avg_sentiment" in n
    assert "headlines" in n
    assert len(n["headlines"]) >= 1


def test_full_context():
    ctx = get_full_context("TSLA")
    assert ctx["ticker"] == "TSLA"
    assert "news" in ctx
    assert "price" in ctx


def test_llm_mock():
    client = LLMClient()
    client.client = None
    msgs = [
        {"role": "system", "content": "You are a bullish analyst."},
        {"role": "user", "content": "Make a bull case for NVDA"}
    ]
    out = client.chat(msgs)
    assert isinstance(out, str)
    assert len(out) > 50
    assert "Bull" in out or "bull" in out.lower() or "NVDA" in out


def test_debate_engine_mock():
    engine = DebateEngine(LLMClient())
    engine.llm.client = None
    result = engine.run("AAPL")
    assert result["ticker"] == "AAPL"
    assert "bull" in result
    assert "bear" in result
    assert "verdict" in result
    assert result["llm_mode"] == "mock"
    assert len(result["bull"]) > 30
    assert len(result["bear"]) > 30
