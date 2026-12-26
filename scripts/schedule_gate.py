"""Decide whether a scheduled GitHub Actions run should execute now.

2038.T trades purely on the Tokyo Stock Exchange (09:00-15:30 JST), with no US cash-close dependency.
Runs on every open Tokyo morning (06:00-14:59 JST) or after Tokyo close (17:00-23:59 JST) when
tomorrow is an open TSE day (pre-computing next-morning signal once Tokyo close & Nomura NAV are ready).
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

from update_signal import JST, is_tse_trading_day


def decide(now: datetime) -> tuple[bool, int]:
    """Return (should_run, seconds_to_wait)."""
    now = now.astimezone(JST)
    today = now.date()
    # Morning runs on open TSE trading days (before market open / mid-session)
    if is_tse_trading_day(today) and 5 <= now.hour < 12:
        return True, 0
    # Evening run after TSE close (17:00+ JST) to publish fresh close & NAV preview
    if is_tse_trading_day(today) and 17 <= now.hour < 22:
        return True, 0
    # Sunday night / holiday evening right before an open TSE morning
    tomorrow = today + timedelta(days=1)
    if not is_tse_trading_day(today) and is_tse_trading_day(tomorrow) and 19 <= now.hour < 23:
        return True, 0
    return False, 0


if __name__ == "__main__":
    run, wait = decide(datetime.now(JST))
    print(f"run={run} wait={wait}s")
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a", encoding="utf-8") as f:
        f.write(f"run={'true' if run else 'false'}\nwait={wait}\n")
