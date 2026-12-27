"""Load daily OHLCV from yfinance into the database, or bring the stored prices up to date.

Usage:
    python -m scripts.backfill_prices --universe live --days 10        # the regular refresh: what is stored + what the site shows
    python -m scripts.backfill_prices                      # legacy 10-ticker list
    python -m scripts.backfill_prices --universe sp500     # full S&P 500 (point-in-time backfill set + semis)
    python -m scripts.backfill_prices --universe sp500 --limit 120   # first 120 (MVP)

V5: batch-downloads via yf.download (fewer rate-limit hits than per-ticker
loops), retries with backoff, and pulls the *point-in-time backfill universe*
(current S&P 500 + names removed since the start date) so cross-sectional
training has the dropped tickers too — survivorship-bias fix. Idempotent
(ON CONFLICT DO UPDATE).

yfinance adjusts old prices for every dividend and split, so new days do not
always fit the stored ones. A stock that is new, whose stored closes no longer
match, or with days missing in between, is loaded from the first stored day on.

After a refresh of the live prices the two answers about the whole universe are
made too, because the free server is too slow for them (app/services/daily_answers.py),
and every model of the site puts its forecasts on record (app/services/accuracy_service.py).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, timedelta

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("backfill")

DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "TSLA", "META", "JPM", "V", "WMT",
]
# Important semis that aren't in the S&P 500 (non-US), per Harry's watchlist.
EXTRA_TICKERS = ["ASML", "TSM", "LITE"]


def resolve_universe(name: str, since: str, limit: int | None) -> list[str]:
    if name == "live":
        from app.db.prices_repo import stored_days
        from scripts.build_demo_snapshot import SITE

        tickers = sorted({*stored_days(), *SITE})
    elif name == "sp500":
        from app.data.universe import backfill_universe

        tickers = backfill_universe(since)
        for t in EXTRA_TICKERS:
            if t not in tickers:
                tickers.append(t)
        tickers = sorted(set(tickers))
    else:
        tickers = list(DEFAULT_TICKERS)
    return tickers[:limit] if limit else tickers


def _fetch_batch(tickers: list[str], start: date, end: date, retries: int = 3):
    import yfinance as yf

    for attempt in range(retries):
        try:
            df = yf.download(
                tickers, start=start, end=end, interval="1d",
                group_by="ticker", auto_adjust=True, threads=True, progress=False,
            )
            if df is not None and not df.empty:
                return df
        except Exception as e:  # noqa: BLE001
            logger.warning(f"  batch attempt {attempt + 1} failed: {e}")
        time.sleep(5 * (attempt + 1))  # backoff
    return None


def _rows_for(df: pd.DataFrame, ticker: str, multi: bool) -> list[dict]:
    try:
        sub = df[ticker] if multi else df
    except KeyError:
        return []
    rows = []
    for idx, row in sub.iterrows():
        close = row.get("Close")
        if close is None or pd.isna(close):
            continue
        rows.append({
            "ticker": ticker,
            "date": idx.date().isoformat(),
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(close),
            "volume": int(row["Volume"]) if not pd.isna(row["Volume"]) else 0,
        })
    return rows


def continues(last: date | None, stored: pd.DataFrame | None, fresh: list[dict]) -> bool:
    """Whether the new days simply follow the stored ones: no day is missing in between and no stored close has changed."""
    if not fresh:
        return True
    if last is None or stored is None or str(last) < fresh[0]["date"]:
        return False
    old = {str(day)[:10]: close for day, close in zip(stored["date"], stored["close"])}
    return all(abs(r["close"] / old[r["date"]] - 1) < 1e-4 for r in fresh if old.get(r["date"]))


def store_daily_answers() -> None:
    """The ranking and its back-test from the new prices, by the ranking model the site uses."""
    from sqlalchemy import text

    from app.db.engine import engine
    from app.db.prices_repo import get_prices_batch
    from app.ml.models import ModelFactory
    from app.services import daily_answers
    from app.services.ranking_service import RankingService, backtest_ranking

    with engine.connect() as con:
        model_id, kind, blob = con.execute(text(
            "select m.id, m.model_type, a.blob from model_registry m join model_artifacts a on a.model_id = m.id "
            "where m.label_type = 'xs_strong' and m.status = 'active' and cast(m.extras as text) like '%\"seeded\": true%' "
            "order by m.created_at desc limit 1")).one()
    model = ModelFactory._registry[kind].from_zip_bytes(bytes(blob))
    prices = get_prices_batch(model.metadata.tickers)
    for name, answer in {
        "ranking": RankingService().rank(model_id=model_id, model=model, prices=prices, top_n=100),
        "ranking_backtest": backtest_ranking(model_id=model_id, model=model, prices=prices),
    }.items():
        if not answer.get("success"):
            raise RuntimeError(f"{name}: {answer.get('error')}")
        daily_answers.store(name, answer)
        logger.info(f"Stored {name}: until {answer.get('as_of') or answer.get('oos_end')}")


FORECAST = {  # how a model of each kind is asked
    "direction": lambda model, ticker: ("/predict", {"ticker": ticker, "model_id": model}),
    "volatility": lambda model, ticker: ("/predict/volatility", {"ticker": ticker, "model_id": model}),
    "meta_label": lambda model, ticker: ("/api/signal-score", {"ticker": ticker, "meta_model_id": model}),
}


def put_on_record() -> None:
    """Ask the live site for the forecasts of all its models, so that it writes them down, and for their scores."""
    import httpx

    from scripts.build_demo_snapshot import API

    def ask(method: str, path: str, **body) -> dict | None:
        for _ in range(3):
            answer = site.request(method, path, **body)
            if answer.status_code != 429:  # so many requests a minute, then a pause
                break
            time.sleep(int(answer.headers["Retry-After"]))
        if answer.is_error:
            logger.warning(f"  {path} {body} answered {answer.status_code}: {answer.text[:200]}")
            return None
        return answer.json()

    asked, stats = 0, []
    with httpx.Client(base_url=API, timeout=90) as site:  # it may have to wake up first
        models = [m for m in ask("GET", "/models?status=active&limit=50")["models"] if m["label_type"] in FORECAST]
        for m in models:
            for ticker in m["tickers"]:
                path, body = FORECAST[m["label_type"]](m["id"], ticker)
                asked += ask("POST", path, json=body) is not None
        for m in models:
            if answer := ask("GET", f"/models/{m['id']}/accuracy"):
                stats.append(answer["stats"])
    logger.info(f"Asked {len(models)} models for {asked} forecasts. On record in the last 30 days: "
                f"{sum(s['total_predictions'] for s in stats)}, scored {sum(s['resolved'] for s in stats)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="default", choices=["default", "sp500", "live"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--batch", type=int, default=40, help="tickers per yf.download call")
    args = ap.parse_args()

    try:
        import yfinance  # noqa: F401
    except ImportError:
        logger.error("yfinance not installed. Run: pip install yfinance")
        return 1
    from app.db.prices_repo import get_prices_batch, stored_days, upsert_prices

    def load(names: list[str], since: date) -> dict[str, list[dict]]:
        df = _fetch_batch(names, since, end)
        return {} if df is None else {t: _rows_for(df, t, isinstance(df.columns, pd.MultiIndex)) for t in names}

    end = date.today()
    start = end - timedelta(days=args.days)
    tickers = resolve_universe(args.universe, since=start.isoformat(), limit=args.limit)
    logger.info(f"Universe '{args.universe}': {len(tickers)} tickers, {start} → {end}")

    known = stored_days()
    first = min((days[0] for days in known.values()), default=start)
    total_rows = 0
    ok = 0
    failed: list[str] = []
    for i in range(0, len(tickers), args.batch):
        batch = tickers[i : i + args.batch]
        logger.info(f"Batch {i // args.batch + 1}: {len(batch)} tickers ({batch[0]}..{batch[-1]})")
        loaded = load(batch, start)
        if not loaded:
            logger.warning(f"  batch failed entirely: {batch}")
            failed.extend(batch)
            continue
        stored = get_prices_batch(batch, since_days=args.days) if start > first else {}
        broken = [t for t in batch if start > first and not continues(known.get(t, (None, None))[1], stored.get(t), loaded[t])]
        if broken:
            logger.info(f"  new, adjusted or with days missing, loading them whole: {broken}")
            whole = load(broken, first)
            loaded |= {t: whole.get(t, []) for t in broken}  # rather nothing new than a break in the series
        for t in batch:
            rows = loaded[t]
            if not rows:
                failed.append(t)
                continue
            upsert_prices(rows)
            total_rows += len(rows)
            ok += 1
        time.sleep(2)  # be gentle between batches

    logger.info("")
    logger.info(f"Done. {total_rows} rows across {ok}/{len(tickers)} tickers.")
    if failed:
        logger.info(f"No data for {len(failed)}: {failed[:15]}{'...' if len(failed) > 15 else ''}")
    if ok and args.universe == "live":
        store_daily_answers()
        put_on_record()
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
