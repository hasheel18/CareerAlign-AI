"""Allow ``uv run python -m evaluation.metrics`` for offline analysis."""

from .analysis import main

if __name__ == "__main__":
    raise SystemExit(main())
