#!/usr/bin/env python3
"""
Bull vs Bear AI Debate - entry point
  python main.py              # launch Streamlit
  python main.py --test       # run tests
  python main.py --debate NVDA  # CLI debate (prints result)
"""

import argparse
import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def run_tests():
    result = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], cwd=ROOT)
    sys.exit(result.returncode)


def run_cli_debate(ticker: str):
    from src.debate import DebateEngine
    from src.llm import LLMClient
    engine = DebateEngine(LLMClient())
    result = engine.run(ticker)
    print(f"\n=== {result['ticker']} | mode={result['llm_mode']} ===\n")
    print("--- BULL ---\n", result["bull"][:800], "\n")
    print("--- BEAR ---\n", result["bear"][:800], "\n")
    print("--- VERDICT ---\n", result["verdict"])


def run_app():
    print("Launching Streamlit...")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.headless", "true"],
        cwd=ROOT
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--debate", type=str, help="Run CLI debate for ticker")
    args = parser.parse_args()

    if args.test:
        run_tests()
    elif args.debate:
        run_cli_debate(args.debate.upper())
    else:
        run_app()


if __name__ == "__main__":
    main()
