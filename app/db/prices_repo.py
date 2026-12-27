from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, Dict, Optional

import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, OperationalError
from app.db.engine import engine


def upsert_prices(rows: List[Dict]) -> None:
    """
    Insert OHLCV rows into prices table, or replace the row of the same (ticker, date):
    the provider corrects old prices for every dividend and split.
    """
    if not rows:
        return

    sql = text("""
        insert into prices (ticker, date, open, high, low, close, volume)
        values (:ticker, :date, :open, :high, :low, :close, :volume)
        on conflict (ticker, date) do update
        set open = excluded.open, high = excluded.high, low = excluded.low,
            close = excluded.close, volume = excluded.volume;
    """)

    with engine.begin() as conn:
        conn.execute(sql, rows)


def stored_days() -> dict[str, tuple]:
    """First and last stored day of every ticker."""
    with engine.connect() as conn:
        rows = conn.execute(text("select ticker, min(date), max(date) from prices group by ticker")).all()
    return {ticker: (first, last) for ticker, first, last in rows}


def get_prices(
    ticker: str,
    limit: int = 30,
) -> List[Dict]:
    """
    Fetch recent OHLCV data by ticker.
    """
    sql = text("""
        select ticker, date, open, high, low, close, volume
        from prices
        where ticker = :ticker
        order by date desc
        limit :limit
    """)

    try:
        with engine.begin() as conn:
            result = conn.execute(
                sql,
                {"ticker": ticker.upper(), "limit": limit},
            )
            rows = result.mappings().all()
    except OperationalError:
        # Table may not exist in test/dev environments — treat as no data
        return []

    return list(rows)


def newest_day(ticker: str = "AAPL") -> Optional[str]:
    """The newest stored day of a stock, by default the one the site opens with; None in a database without prices."""
    try:
        with engine.connect() as conn:
            day = conn.execute(text("select max(date) from prices where ticker = :ticker"), {"ticker": ticker}).scalar()
    except DBAPIError:
        return None
    return str(day) if day else None


def _since_last_hole(df: pd.DataFrame) -> pd.DataFrame:
    """The days after the last break of more than two weeks. A few names come back months later (a merger, a new listing);
    returns and averages across such a hole would mean nothing."""
    holes = pd.to_datetime(df["date"]).diff() > pd.Timedelta(days=14)
    return df[holes.cumsum() == holes.sum()].reset_index(drop=True) if holes.any() else df


def get_prices_batch(
    tickers: List[str],
    since_days: int = 520,
) -> Dict[str, pd.DataFrame]:
    """Fetch recent OHLCV for many tickers with a few queries (V5 Phase D ranking).

    Avoids N round-trips when scoring the whole universe. Returns a dict mapping
    each ticker to its rows as an ascending-by-date DataFrame; tickers with no
    rows in the window are absent. Empty/error → {}.
    """
    if not tickers:
        return {}

    since = datetime.now(timezone.utc).date() - timedelta(days=since_days)
    sql = text("""
        select ticker, date, open, high, low, close, volume
        from prices
        where ticker = any(:tickers) and date >= :since
        order by ticker, date
    """)
    names = [t.upper() for t in tickers]
    out: Dict[str, pd.DataFrame] = {}
    try:
        with engine.begin() as conn:
            # In parts: the rows of the whole universe at once do not fit into the free server's memory.
            for i in range(0, len(names), 50):
                rows = conn.execute(sql, {"tickers": names[i:i + 50], "since": since}).mappings().all()
                for ticker, df in pd.DataFrame([dict(r) for r in rows]).groupby("ticker") if rows else ():
                    out[ticker] = _since_last_hole(df.sort_values("date").reset_index(drop=True))
    except OperationalError:
        return {}
    return out


def get_prices_df(
    ticker: str,
    limit: int = 500,
) -> Optional[pd.DataFrame]:
    """
    Fetch OHLCV data as a DataFrame for strategy calculations.
    
    Args:
        ticker: Stock ticker symbol
        limit: Maximum rows to return
        
    Returns:
        DataFrame with columns: date, open, high, low, close, volume
        Returns None if no data found
    """
    rows = get_prices(ticker, limit)
    
    if not rows:
        return None
    
    df = pd.DataFrame(rows)
    # Sort by date ascending for time-series analysis
    df = df.sort_values("date").reset_index(drop=True)
    
    return df
