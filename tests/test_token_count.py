# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""A clip of n * 0.08 s must give exactly n tokens (float-error regression test).

    python tests/test_token_count.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from livefoley.video import MAX_TOKENS, tokens_for_seconds  # noqa: E402


def test_token_count():
    for n in range(4, MAX_TOKENS + 1):
        sec = n / 12.5
        for s in (sec, n * 0.08, round(n * 0.08, 2)):
            got = tokens_for_seconds(s)
            assert got == n - n % 2, (n, s, got)
        assert tokens_for_seconds(sec + 0.079) == n - n % 2 or n % 2 == 1
    assert tokens_for_seconds(30.0) == MAX_TOKENS


if __name__ == "__main__":
    test_token_count()
    print("ok")
