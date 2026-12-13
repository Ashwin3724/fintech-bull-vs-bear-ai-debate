# Bull vs Bear AI Debate

**Two LLM agents debate a stock using live-style financial data, news sentiment, and fundamentals. A Judge agent delivers a reasoned verdict.**

Portfolio FinTech project demonstrating multi-agent LLM orchestration + market data integration.

## What It Does

1. Fetches price history, key fundamentals, and seeded news sentiment for a ticker (yfinance when available, robust mock otherwise).
2. Bull agent builds the strongest long case from the data.
3. Bear agent builds the strongest short / risk case.
4. Judge agent weighs both sides and issues a verdict (BULLISH / BEARISH / NEUTRAL) with conviction and practical guidance.

Works fully offline in mock mode. Set OPENAI_API_KEY (or compatible) for live LLM debates.

## Architecture

```
[Ticker input]
      |
[Data Fetcher]  yfinance or synthetic price/fundamentals/news
      |
[DebateEngine]
  - Bull Agent  (system prompt + context)
  - Bear Agent  (system prompt + context)
  - Judge Agent (both cases + data)
      |
[Streamlit UI]  dark fintech layout, price chart, side-by-side cases, verdict box
```

## Tech Stack

- Python 3.10+
- Streamlit + Plotly
- yfinance (optional, graceful fallback)
- OpenAI-compatible client (optional)
- Pandas / NumPy
- Pytest

## How to Run

```bash
cd fintech-bull-vs-bear-ai-debate
pip install -r requirements.txt

# Optional: enable live LLM
cp .env.example .env
# edit .env and add OPENAI_API_KEY=...

python main.py                  # Streamlit UI
python main.py --debate NVDA    # CLI debate
python main.py --test
```

## License

MIT — portfolio / educational use.
